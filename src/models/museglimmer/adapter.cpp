// src/models/museglimmer/adapter.cpp - Muse Glimmer 1.5 INT4 on the shared dense stack.
#include "models/museglimmer/adapter.hpp"

#include "models/museglimmer/meta.hpp"

#include "basalt/core/diag.hpp"
#include "basalt/core/gpu_mem_info.hpp"
#include "basalt/core/loader.hpp"
#include "basalt/core/model_file.hpp"
#include "basalt/log.hpp"
#include "basalt/model/flags.hpp"
#include "basalt/program/flag_rules.hpp"
#include "basalt/program/grammar/tool_form.hpp"
#include "basalt/program/options.hpp"
#include "unicode_flags.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdlib>
#include <map>
#include <memory>
#include <optional>
#include <string>
#include <vector>

namespace basalt::models::museglimmer {
namespace {

constexpr int kMaxSpec = 32;  // dense::kWindow; the pack's own block is 16
constexpr uint64_t kMargin = 512ull << 20;

program::VramReserve vram_reserve(const model::LoadRequest& req) {
    return program::resolve_vram_reserve(req.vram_reserve_given, req.vram_reserve_mib, 0, 0);
}

uint64_t weight_bytes(const TensorInfo& t) { return (tensor_payload_bytes(t) + 255) & ~(uint64_t) 255; }

bool has_tensor(const GgufFile& gg, const char* name) {
    for (const TensorInfo& t : gg.tensors())
        if (t.name == name) return true;
    return false;
}

bool valid_kv(const std::string& kv) {
    return kv.empty() || kv == "fp16" || kv == "int8" || kv == "nvfp4" || kv == "k8v5";
}

dense::Options run_options(const GgufFile& gg, const model::LoadRequest& req) {
    dense::Options o;
    o.max_context = std::min(req.max_context > 0 ? req.max_context : kContextLength, kContextLength);
    o.sessions = std::max(req.sessions, 1);
    o.spec = req.spec;
    o.draft = req.draft;
    o.drafter = req.draft && has_tensor(gg, "dflash.fc.0.weight") ? dense::Drafter::Block : dense::Drafter::None;
    // FRACQ4 products allocate stream-ordered scratch.  Direct launches are required for this pack, including its drafter.
    o.no_graph = true;
    o.vision = false;  // text-only MVP
    o.kv_int8 = req.kv == "int8" || req.kv == "nvfp4";
    o.kv_fp4 = req.kv == "nvfp4";
    o.kv_k8v5 = req.kv == "k8v5";
    o.kv_resident = req.kv_resident;
    o.kv_pool = req.kv_pool && req.kv_resident == 0;
    o.arch = kArch;
    return o;
}

/// The packed DFlash 2 shape in museglimmer.dflash.* metadata.
bool block_meta(const GgufFile& gg, dense::BlockDrafter& d, int H, int n_layers, int n_vocab, std::string& err) {
    const auto u = [&](const char* k) {
        const MetaValue* v = gg.get(std::string(kArch) + ".dflash." + k);
        return v ? (int) v->u : 0;
    };
    const auto f = [&](const char* k) {
        const MetaValue* v = gg.get(std::string(kArch) + ".dflash." + k);
        return v ? (float) v->num() : 0.0f;
    };
    d.block = u("block_size");
    d.mask_id = u("mask_token_id");
    d.conv_group = u("conv_group");
    d.rank = u("selector_rank");
    d.top_k = u("selector_top_k");
    d.window = u("sliding_window");
    d.n_head = u("attention.head_count");
    d.n_kv = u("attention.head_count_kv");
    d.head_dim = u("attention.key_length");
    d.theta = f("rope.freq_base");
    d.eps = f("attention.layer_norm_rms_epsilon");
    const int n_blocks = u("block_count");
    const int conv_kernel = u("conv_kernel");

    d.target_layers.clear();
    if (const MetaValue* t = gg.get(std::string(kArch) + ".dflash.target_layers"))
        for (const MetaValue& x : t->items) d.target_layers.push_back((int) x.u);
    bool targets_ok = !d.target_layers.empty();
    for (size_t j = 0; j < d.target_layers.size(); ++j) {
        const int tl = d.target_layers[j];
        targets_ok = targets_ok && tl >= 0 && tl < n_layers && (j == 0 || tl > d.target_layers[j - 1]);
    }
    const bool conv_ok = (conv_kernel == 0 && d.conv_group == 0) ||
                         (conv_kernel == 2 && d.conv_group > 0 && H % d.conv_group == 0);
    if (d.block < 2 || d.block > kMaxSpec || !targets_ok || !conv_ok || n_blocks <= 0 || d.mask_id < 0 ||
        d.mask_id >= n_vocab || d.n_kv <= 0 || d.n_head <= 0 || d.n_head % d.n_kv != 0 || d.n_head / d.n_kv > 16 ||
        (d.head_dim != 128 && d.head_dim != 256) || d.top_k <= 0 || d.top_k > 64 || d.rank <= 0 || d.rank % 32 != 0 ||
        d.window <= 0 || d.theta <= 0.0f || d.eps <= 0.0f) {
        err = "museglimmer: the pack's block drafter has a shape the engine does not run";
        return false;
    }
    d.present = true;
    return true;
}

class Loaded final : public model::LoadedModel {
public:
    ~Loaded() override {
        model_.reset();
        if (weights_) cudaFree(weights_);
        if (embd_) cudaFreeHost(embd_);
    }

    const model::ModelDesc& desc() const override { return desc_; }

    model::Result plan(const model::LoadRequest& req, core::LoadPlan& reads,
                       std::vector<std::unique_ptr<model::ModelSession>>&) override {
        if (req.paths.empty()) return {model::Status::Error, "museglimmer: no model path"};
        if (req.gpus.cards.size() > 1) return {model::Status::Error, "museglimmer: one card only"};
        if (req.vision) return {model::Status::Error, "museglimmer: this MVP is text-only"};
        if (req.max_context < 0 || req.spec < 0 || !valid_kv(req.kv))
            return {model::Status::Error, "museglimmer: invalid context, speculation window or KV format"};
        program::log_vram_reserve("basalt museglimmer", vram_reserve(req));
        std::string err;
        if (!plan_load(req, reads, err)) return {model::Status::Error, err};
        return {};
    }

    model::Result attach(const model::LoadRequest& req, std::vector<std::unique_ptr<model::ModelSession>>& sessions) override {
        if (!model_) return {model::Status::Error, "museglimmer: the model was not planned"};
        std::string err;
        if (!dense::attach_drafter(*model_, err)) return {model::Status::Error, err};
        for (int i = 0; i < std::max(req.sessions, 1); ++i) {
            if (i > 0 && !dense::room_for_session(*model_, reserve_)) {
                basalt::log::info("basalt museglimmer", "%d slots of %d: the next would leave the KV pool short of one conversation",
                                  i, req.sessions);
                break;
            }
            std::unique_ptr<model::ModelSession> s = dense::make_session(*model_, err);
            if (!s) return {model::Status::Error, err};
            sessions.push_back(std::move(s));
        }
        if (!dense::size_kv_pool(*model_, reserve_, err)) return {model::Status::Error, err};
        return {};
    }

private:
    bool plan_load(const model::LoadRequest& req, core::LoadPlan& reads, std::string& err) {
        const std::string& path = req.paths.front();
        core::ModelFile file;
        std::string meta_err;
        if (file.open(path, meta_err)) {
            if (!file.load_meta(meta_err) || !file.register_gguf_view(meta_err)) {
                err = meta_err;
                return false;
            }
        }
        std::unique_ptr<GgufFile> gg;
        try {
            gg = std::make_unique<GgufFile>(path);
        } catch (const std::exception& e) {
            err = std::string("museglimmer: ") + e.what();
            return false;
        }

        desc_ = describe_meta(*gg);
        dense::Geometry g = geometry(*gg, err);
        if (!err.empty()) return false;
        dense::Options o = run_options(*gg, req);
        const bool want_block = o.drafter == dense::Drafter::Block;
        const int H = g.n_embd;
        const int AQ = g.n_head * g.head_dim, KV = g.n_kv * g.head_dim;

        tensors_.clear();
        for (const TensorInfo& t : gg->tensors()) tensors_[t.name] = t;
        plan_file_ = plan_.file(path);

        // One aligned device allocation for every tensor the load places there.  The embedding is the exception: it stays
        // in mapped pinned host memory and is read directly into that allocation below.
        uint64_t bytes = 0;
        for (const TensorInfo& t : gg->tensors()) {
            if (t.name == "token_embd.weight" || (!want_block && t.name.starts_with("dflash."))) continue;
            const uint64_t b = tensor_payload_bytes(t);
            if (b == 0) {
                err = "museglimmer: " + t.name + " has an unsupported shape or type";
                return false;
            }
            bytes += weight_bytes(t);
        }
        if (bytes == 0 || cudaMalloc((void**) &weights_, bytes) != cudaSuccess) {
            (void) cudaGetLastError();
            weights_ = nullptr;
            err = "museglimmer: out of device memory for " + std::to_string((unsigned long long) (bytes >> 20)) + " MiB of weights";
            return false;
        }
        weights_size_ = bytes;
        weights_used_ = 0;
        dev_bytes_ = 0;
        n_tensors_ = 0;

        dense::Weights w;
        const TensorInfo* te = need(*gg, "token_embd.weight", kTypeBf16, (int64_t) H * g.n_vocab, err);
        if (!te) return false;
        if (te->shape.size() != 2 || te->shape[0] != (uint64_t) H || te->shape[1] != (uint64_t) g.n_vocab) {
            err = "museglimmer: token_embd.weight has the wrong shape";
            return false;
        }
        const uint64_t embedding_bytes = tensor_payload_bytes(*te);
        if (cudaHostAlloc(&embd_, embedding_bytes, cudaHostAllocMapped | cudaHostAllocPortable) != cudaSuccess) {
            (void) cudaGetLastError();
            embd_ = nullptr;
            err = "museglimmer: out of page-locked memory for the token embedding";
            return false;
        }
        core::LoadItem embedding;
        embedding.file = plan_file_;
        embedding.off = gg->data_start() + te->offset;
        embedding.bytes = embedding_bytes;
        embedding.host = (uint8_t*) embd_;
        plan_.add(embedding);
        void* dev_embd = nullptr;
        if (cudaHostGetDevicePointer(&dev_embd, embd_, 0) != cudaSuccess) {
            (void) cudaGetLastError();
            err = "museglimmer: cannot map the token embedding for the device";
            return false;
        }
        w.embd = (const uint16_t*) dev_embd;
        o.host_embedding_bytes = embedding_bytes;

        w.out_norm = floats(*gg, "output_norm.weight", H, err);
        if (!w.out_norm || !linear(*gg, "output", g.n_vocab, H, w.head, err)) return false;
        w.logit_scale = (float) key_f(*gg, "output_multiplier");
        w.logit_softcap = (float) key_f(*gg, "final_logit_softcapping");

        for (int il = 0; il < g.n_layers; ++il) {
            dense::Layer L;
            L.kind = g.kinds[(size_t) il];
            const std::string p = "blk." + std::to_string(il) + ".";
            L.attn_norm = floats(*gg, p + "attn_norm.weight", H, err);
            L.ffn_norm = floats(*gg, p + "ffn_norm.weight", H, err);
            L.attn_post_norm = floats(*gg, p + "post_attention_norm.weight", H, err);
            L.ffn_post_norm = floats(*gg, p + "post_ffw_norm.weight", H, err);
            L.q_norm = floats(*gg, p + "attn_q_norm.weight", g.head_dim, err);
            L.k_norm = floats(*gg, p + "attn_k_norm.weight", g.head_dim, err);
            if (!L.attn_norm || !L.ffn_norm || !L.attn_post_norm || !L.ffn_post_norm || !L.q_norm || !L.k_norm) return false;
            if (!linear(*gg, p + "attn_q", 2 * AQ, H, L.q, err) || !linear(*gg, p + "attn_k", KV, H, L.k, err) ||
                !linear(*gg, p + "attn_v", KV, H, L.v, err) || !linear(*gg, p + "attn_output", H, AQ, L.o, err) ||
                !linear(*gg, p + "ffn_gate", g.n_ff, H, L.gate, err) || !linear(*gg, p + "ffn_up", g.n_ff, H, L.up, err) ||
                !linear(*gg, p + "ffn_down", H, g.n_ff, L.down, err))
                return false;
            w.layers.push_back(L);
        }
        if (want_block && !block_drafter(*gg, w.dflash, H, g.n_layers, o.max_context, err)) return false;

        o.gpu_weight_bytes = weights_size_;
        reserve_ = (uint64_t) vram_reserve(req).mib << 20;
        size_t free_b = 0, total_b = 0;
        basalt::core::gpu_mem_info(&free_b, &total_b);
        const uint64_t full_s = dense::session_bytes(g, o.max_context, false, o.kv_format(), o.kv_resident);
        const uint64_t block_s = want_block ? dense::block_session_bytes(g, w.dflash) : 0;
        const uint64_t slots = o.kv_pool ? 1 : (uint64_t) o.sessions;
        const uint64_t need_b = dense::shared_bytes(g, o.max_context, o.sessions, o.kv_format(), o.kv_resident) +
                                slots * (full_s + block_s) + reserve_ + kMargin;
        if (need_b > free_b) {
            err = "museglimmer: " + std::to_string(o.sessions) + " session(s) of " + std::to_string((long long) o.max_context) +
                  " cells need " + std::to_string((unsigned long long) (need_b >> 20)) + " MiB, " +
                  std::to_string((unsigned long long) (free_b >> 20)) + " MiB are free; lower --max-context or --max-running";
            return false;
        }
        model_ = dense::make_model(g, w, o, err);
        if (!model_) return false;
        basalt::log::info("basalt museglimmer", "%zu tensors, %.2f GiB on the GPU, %.2f GiB of embedding in page-locked RAM; context %lld",
                          n_tensors_, (double) dev_bytes_ / 1073741824.0, (double) embedding_bytes / 1073741824.0,
                          (long long) o.max_context);
        reads.append(plan_);
        return true;
    }

    bool block_drafter(const GgufFile& gg, dense::BlockDrafter& d, int H, int n_layers, int64_t max_context, std::string& err) {
        if (!block_meta(gg, d, H, n_layers, (int) desc_.n_vocab, err)) return false;
        d.window = (int) std::min<int64_t>(d.window, max_context);
        d.layers.clear();
        d.fc.clear();
        d.present = false;
        const int layers = (int) key_u(gg, "dflash.block_count");
        const int ff = (int) key_u(gg, "dflash.feed_forward_length");
        if (ff <= 0) {
            err = "museglimmer: the pack's block drafter has an invalid feed_forward_length";
            return false;
        }
        const int AQ = d.n_head * d.head_dim, KV = d.n_kv * d.head_dim;
        const int conv = d.conv_group > 0 ? 4 * (H / d.conv_group) : 0;
        for (size_t j = 0; j < d.target_layers.size(); ++j) {
            d.fc.emplace_back();
            if (!linear(gg, "dflash.fc." + std::to_string(j), H, H, d.fc.back(), err)) return false;
        }
        d.hidden_norm = floats(gg, "dflash.hidden_norm.weight", H, err);
        d.norm = floats(gg, "dflash.norm.weight", H, err);
        if (!d.hidden_norm || !d.norm) return false;

        for (int l = 0; l < layers; ++l) {
            const std::string p = "dflash.blk." + std::to_string(l) + ".";
            dense::BlockDrafter::Layer L;
            L.attn_norm = floats(gg, p + "attn_norm.weight", H, err);
            L.ffn_norm = floats(gg, p + "post_attention_norm.weight", H, err);
            L.q_norm = floats(gg, p + "attn_q_norm.weight", d.head_dim, err);
            L.k_norm = floats(gg, p + "attn_k_norm.weight", d.head_dim, err);
            if (!L.attn_norm || !L.ffn_norm || !L.q_norm || !L.k_norm) return false;
            if (conv > 0) {
                L.base_a = floats(gg, p + "attn_conv.base", 4 * (int64_t) H, err);
                L.base_f = floats(gg, p + "ffn_conv.base", 4 * (int64_t) H, err);
                if (!L.base_a || !L.base_f || !linear(gg, p + "attn_conv", conv, H, L.conv_a, err) ||
                    !linear(gg, p + "ffn_conv", conv, H, L.conv_f, err))
                    return false;
            }
            if (!linear(gg, p + "attn_q", AQ, H, L.q, err) || !linear(gg, p + "attn_k", KV, H, L.k, err) ||
                !linear(gg, p + "attn_v", KV, H, L.v, err) || !linear(gg, p + "attn_output", H, AQ, L.o, err) ||
                !linear(gg, p + "ffn_gate", ff, H, L.gate, err) || !linear(gg, p + "ffn_up", ff, H, L.up, err) ||
                !linear(gg, p + "ffn_down", H, ff, L.down, err))
                return false;
            d.layers.push_back(L);
        }
        d.sel_h = bf16(gg, "dflash.selector.hidden.weight", (int64_t) d.rank * H, err);
        d.pred = bf16(gg, "dflash.selector.pred", (int64_t) d.rank * desc_.n_vocab, err);
        d.succ = bf16(gg, "dflash.selector.succ", (int64_t) d.rank * desc_.n_vocab, err);
        if (!d.sel_h || !d.pred || !d.succ) return false;
        if (gg.find("dflash.selector.unary_scale") != nullptr) {
            d.sel_u_scale = floats(gg, "dflash.selector.unary_scale", d.block - 1, err);
            d.sel_c_scale = floats(gg, "dflash.selector.corr_scale", d.block - 1, err);
            if (!d.sel_u_scale || !d.sel_c_scale) return false;
        }
        d.present = true;
        return true;
    }

    const TensorInfo* need(const GgufFile&, const std::string& name, int type, int64_t elems, std::string& err) {
        auto it = tensors_.find(name);
        if (it == tensors_.end()) {
            err = "museglimmer: the pack has no " + name;
            return nullptr;
        }
        const TensorInfo* t = &it->second;
        if ((int) t->type != type || (int64_t) t->elements() != elems || tensor_payload_bytes(*t) == 0) {
            err = "museglimmer: " + name + " is not the expected type and size";
            return nullptr;
        }
        return t;
    }

    const float* floats(const GgufFile& gg, const std::string& name, int64_t elems, std::string& err) {
        const TensorInfo* t = need(gg, name, kTypeF32, elems, err);
        return t ? (const float*) upload(gg, *t, err) : nullptr;
    }

    const uint16_t* bf16(const GgufFile& gg, const std::string& name, int64_t elems, std::string& err) {
        const TensorInfo* t = need(gg, name, kTypeBf16, elems, err);
        return t ? (const uint16_t*) upload(gg, *t, err) : nullptr;
    }

    bool linear(const GgufFile& gg, const std::string& base, int64_t rows, int64_t cols, dense::Linear& l, std::string& err) {
        const std::string name = base + ".weight";
        auto it = tensors_.find(name);
        if (it == tensors_.end()) {
            err = "museglimmer: the pack has no " + name;
            return false;
        }
        const TensorInfo& t = it->second;
        if (t.type != kTypeFracq4 && t.type != kTypeQ8_0) {
            err = "museglimmer: " + name + " is " + ggml_type_name(t.type) + "; the dense kernels read FRACQ4 and Q8_0";
            return false;
        }
        if (t.shape.size() != 2 || t.shape[0] != (uint64_t) cols || t.shape[1] != (uint64_t) rows) {
            err = "museglimmer: " + name + " has the wrong shape";
            return false;
        }
        const TensorInfo* checked = need(gg, name, t.type, rows * cols, err);
        if (!checked) return false;
        l.type = (int) t.type;
        l.rows = rows;
        l.cols = cols;
        l.w = upload(gg, t, err);
        return l.w != nullptr;
    }

    void* take(uint64_t bytes, const std::string& name, std::string& err) {
        const uint64_t need_bytes = (bytes + 255) & ~(uint64_t) 255;
        if (weights_used_ > weights_size_ || need_bytes > weights_size_ - weights_used_) {
            err = "museglimmer: " + name + " does not fit the weights' block";
            return nullptr;
        }
        void* d = weights_ + weights_used_;
        weights_used_ += need_bytes;
        ++n_tensors_;
        return d;
    }

    void* upload(const GgufFile& gg, const TensorInfo& t, std::string& err) {
        const uint64_t bytes = tensor_payload_bytes(t);
        void* d = take(bytes, t.name, err);
        if (!d) return nullptr;
        core::LoadItem it;
        it.file = plan_file_;
        it.off = gg.data_start() + t.offset;
        it.bytes = bytes;
        it.dev = d;
        cudaGetDevice(&it.device);
        plan_.add(it);
        dev_bytes_ += bytes;
        return d;
    }

    model::ModelDesc desc_;
    dense::ModelPtr model_;
    std::map<std::string, TensorInfo> tensors_;
    uint8_t* weights_ = nullptr;
    uint64_t weights_size_ = 0, weights_used_ = 0, dev_bytes_ = 0;
    size_t n_tensors_ = 0;
    void* embd_ = nullptr;
    core::LoadPlan plan_;
    int plan_file_ = 0;
    uint64_t reserve_ = 0;
};

int draft_block(const std::string& path) {
    core::ModelFile file;
    std::string err;
    if (path.empty() || !file.open(path, err) || !file.load_meta(err)) return 0;
    const core::Json* kv = file.meta().get("gguf_kv");
    const core::Json* n = kv ? kv->get("museglimmer.dflash.block_size") : nullptr;
    if (!n || !n->is_number()) return 0;
    return std::clamp((int) n->num(), 0, kMaxSpec);
}

bool has_drafter(const std::string& path) {
    core::ModelFile file;
    std::string err;
    if (path.empty() || !file.open(path, err) || !file.load_meta(err)) return false;
    const core::Json* tensors = file.meta().get("tensors");
    return tensors && tensors->get("dflash.fc.0.weight") != nullptr;
}

class Adapter final : public model::ModelAdapter {
public:
    const char* arch() const override { return kArch; }
    std::string validate(const GgufFile& g) const override { return validate_meta(g); }
    model::ModelDesc describe(const GgufFile& g) const override { return describe_meta(g); }
    std::unique_ptr<model::LoadedModel> make_model() const override { return std::make_unique<Loaded>(); }

    model::TokenizerSpec tokenizer_spec() const override { return {"tokenizer.ggml.tokens", "museglimmer"}; }
    PreTokenizer pretokenizer() const override { return {"museglimmer", program::tokenizer::pretok_o200k, true}; }

    program::grammar::ToolForm tool_form() const override {
        program::grammar::ToolForm f;
        f.call_open = "<atem:function_calls>\n";
        f.call_close = "</atem:function_calls>";
        f.fn_open = "<atem:invoke name=\"";
        f.fn_mid = "\">\n";
        f.fn_close = "</atem:invoke>\n";
        f.param_open = "<atem:parameter name=\"";
        f.param_mid_text = "\">";
        f.param_mid_value = "\">";
        f.param_close = "</atem:parameter>\n";
        f.text_end = "</atem:parameter>";
        f.calls_share_block = true;
        f.trigger = "<atem:function_calls>";
        return f;
    }

    model::TokenNames token_names() const override {
        return {{"<|eot|>", "<|end_of_text|>"}, "<|start|>", "<|patch|>", "<|video|>", "assistant", "system"};
    }

    int max_slots() const override { return 64; }
    bool pooled_slots(const program::CommonOptions& o) const override { return o.kv_pool && o.kv_resident == 0; }
    int quality_window() const override { return 0; }
    program::GpuModes gpu_modes() const override { return {0, 0, 0}; }

    bool parse_flag(const std::string& a, model::FlagArgs& args, program::CommonOptions& o, int&) const override {
        if (a == "--spec") {
            o.spec = std::atoi(args.next("--spec"));
            o.spec_given = true;
        } else if (a == "--kv") {
            o.kv = args.next("--kv");
        } else if (a == "--kv-resident") {
            o.kv_resident = std::atoll(args.next("--kv-resident"));
        } else if (a == "--suffix-draft") {
            o.suffix_draft = std::max(0, std::atoi(args.next("--suffix-draft")));
        } else if (a == "--draft-log") {
            basalt::core::diagnostics().draft_log = args.next("--draft-log");
        } else if (a == "--diag-tree-verify") {
            basalt::core::diagnostics().exp["dense-tree-check"] = 1.0;
        } else {
            return false;
        }
        return true;
    }

    int planned_spec(const program::CommonOptions& o) const override {
        const int block = draft_block(o.model);
        const bool has = has_drafter(o.model);
        if (o.spec_given) return o.spec >= 2 && has ? std::min(o.spec, kMaxSpec) : 0;
        return has ? (block > 0 ? block : 16) : 0;
    }

    std::optional<int> finish_flags(program::CommonOptions& o) const override {
        if (!valid_kv(o.kv)) {
            basalt::log::error("basalt museglimmer", "--kv %s: fp16 (the default), int8, nvfp4 or k8v5", o.kv.c_str());
            return 2;
        }
        if ((o.kv == "nvfp4" || o.kv == "k8v5") && o.kv_resident > 0) {
            basalt::log::error("basalt museglimmer", "--kv %s keeps every cell on the card: leave --kv-resident off", o.kv.c_str());
            return 2;
        }
        if (o.kv_resident < 0) {
            basalt::log::error("basalt museglimmer", "--kv-resident %lld: cells per attention layer kept in VRAM, or 0 (all)",
                               (long long) o.kv_resident);
            return 2;
        }
        if (o.spec_given && (o.spec < 0 || o.spec > kMaxSpec)) {
            basalt::log::error("basalt museglimmer", "--spec %d: 0 (off) to %d", o.spec, kMaxSpec);
            return 2;
        }
        const bool has = has_drafter(o.model);
        const int block = draft_block(o.model);
        if (!o.spec_given) o.spec = has ? (block > 0 ? block : 16) : 0;
        if (o.spec >= 2 && !has) {
            basalt::log::warn("basalt museglimmer", "--spec %d off: the pack has no drafter", o.spec);
            o.spec = 0;
        }
        return std::nullopt;
    }
};

}  // namespace

std::unique_ptr<model::ModelAdapter> make_adapter() { return std::make_unique<Adapter>(); }

}  // namespace basalt::models::museglimmer
