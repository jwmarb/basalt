// src/models/museglimmer/adapter.cpp - Muse Glimmer 1.5 INT4 on the shared dense stack.
#include "models/museglimmer/adapter.hpp"

#include "models/museglimmer/meta.hpp"

#include "basalt/core/diag.hpp"
#include "basalt/core/gpu_mem_info.hpp"
#include "basalt/core/loader.hpp"
#include "basalt/core/model_file.hpp"
#include "basalt/core/on_device.hpp"
#include "basalt/core/prompt_stage.hpp"
#include "basalt/log.hpp"
#include "basalt/model/flags.hpp"
#include "basalt/model/peer_hooks.hpp"
#include "basalt/model/split_hooks.hpp"
#include "basalt/program/flag_rules.hpp"
#include "basalt/program/grammar/tool_form.hpp"
#include "basalt/program/options.hpp"
#include "unicode_flags.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdlib>
#include <cstdio>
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
    const int64_t pack_ctx = pack_context(gg);
    o.max_context = std::min<int64_t>(req.max_context > 0 ? req.max_context : pack_ctx, pack_ctx);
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
    o.kv_pool = false;  // sliding-window layers keep their own ring caches
    o.prompt_chunk = req.gpus.mode == program::GpuMode::Peer ? 512
                       : req.gpus.mode == program::GpuMode::Split ? dense::kChunk : 0;
    o.arch = kArch;
    return o;
}

/// Whether the load places tensor `name` on a card: its layers [lo, hi), and with lo == 0 the head and block drafter.
bool on_card(const std::string& name, const dense::Options& o, int lo, int hi) {
    if (name.starts_with("blk.")) {
        const int il = std::atoi(name.c_str() + 4);
        return il >= lo && il < hi;
    }
    return lo == 0 && (name.starts_with("output") ||
                       (o.drafter == dense::Drafter::Block && name.starts_with("dflash.")));
}

/// The dense stack's split spec from the pack's aligned weights, with each device's free memory less its reserve.
model::SplitSpec plan_pack(const GgufFile& gg, const dense::Geometry& g, const dense::Options& o,
                           const dense::BlockDrafter& bd, const std::vector<int>& devices, int reserve_mib) {
    std::vector<uint64_t> layer((size_t) g.n_layers, 0);
    uint64_t main_weights = 0;
    for (const TensorInfo& t : gg.tensors()) {
        if (t.name.starts_with("blk.")) {
            const int il = std::atoi(t.name.c_str() + 4);
            if (il >= 0 && il < g.n_layers) layer[(size_t) il] += weight_bytes(t);
        } else if (on_card(t.name, o, 0, 0)) {
            main_weights += weight_bytes(t);
        }
    }
    const uint64_t reserve = ((uint64_t) std::max(reserve_mib, 0) << 20) + kMargin;
    model::SplitSpec s = dense::split_spec(g, o, bd, layer, main_weights, (int) devices.size());
    for (size_t i = 0; i < devices.size(); ++i) {
        size_t free_b = 0, total = 0;
        const core::OnDevice on(devices[i]);
        basalt::core::gpu_mem_info(&free_b, &total);
        const uint64_t keep = i == 0 ? reserve : kMargin;
        s.room.push_back(free_b > keep ? free_b - keep : 0);
    }
    return s;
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
    d.layers.clear();
    for (int l = 0; l < n_blocks; ++l) d.layers.emplace_back();
    d.present = true;
    return true;
}

class Loaded final : public model::LoadedModel, private model::PeerHooks, private model::SplitHooks {
public:
    ~Loaded() override {
        const core::OnDevice on(main_dev_);
        model_.reset();
        for (auto& [dev, b] : blocks_) {
            const core::OnDevice on(dev);
            cudaFree(b.base);
        }
        if (embd_) cudaFreeHost(embd_);
    }

    const model::ModelDesc& desc() const override { return desc_; }

    std::string gpu_report(int card) const override {
        if (card < 0) return {};
        if (split_at_ > 0) return split_report((size_t) card);
        if (card == 0) return peer_main();
        return peer_report((size_t) card);
    }

    model::Result plan(const model::LoadRequest& req, core::LoadPlan& reads,
                       std::vector<std::unique_ptr<model::ModelSession>>&) override {
        if (req.paths.empty()) return {model::Status::Error, "museglimmer: no model path"};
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
        const core::OnDevice on(main_dev_);
        std::string err;
        if (!dense::attach_drafter(*model_, err)) return {model::Status::Error, err};
        if (stage_.device >= 0) {
            if (!dense::warm_prompt_split(*model_, err)) return {model::Status::Error, err};
            core::log_prompt_split("basalt museglimmer", {stage_});
        }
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
        if (std::any_of(g.layer_window.begin(), g.layer_window.end(), [](int w) { return w > 0; }) && (o.kv_fp4 || o.kv_k8v5)) {
            err = "museglimmer: sliding-window attention supports fp16 or int8 KV; use --kv int8";
            return false;
        }
        const bool want_block = o.drafter == dense::Drafter::Block;
        const int H = g.n_embd;

        tensors_.clear();
        for (const TensorInfo& t : gg->tensors()) tensors_[t.name] = t;

        dense::BlockDrafter bd_meta;
        if (want_block && !block_meta(*gg, bd_meta, H, g.n_layers, (int) desc_.n_vocab, err)) return false;
        if (want_block) bd_meta.window = (int) std::min<int64_t>(bd_meta.window, o.max_context);
        if (req.gpus.cards.size() > 1 && !plan_cards(*gg, g, o, bd_meta, req, err)) return false;

        plan_file_ = plan_.file(path);
        stage_file_ = stage_plan_.file(path);
        const bool many = bounds_.size() > 2;
        int main_dev = 0;
        if (!req.gpus.cards.empty()) main_dev = req.gpus.cards[0].device;
        else if (cudaGetDevice(&main_dev) != cudaSuccess) main_dev = 0;
        main_dev_ = main_dev;
        dev_bytes_ = 0;
        peer_bytes_ = 0;
        n_tensors_ = 0;
        reserve_ = (uint64_t) vram_reserve(req).mib << 20;

        {   // Allocate and load each card's weights on that card; the embedding stays mapped host memory.
            const core::OnDevice main_on(main_dev);
            if (many) {
                const int nc = (int) bounds_.size() - 1;
                for (int c = 0; c < nc; ++c) {
                    const core::OnDevice on(req.gpus.cards[(size_t) c].device);
                    if (!reserve_block(*gg, o, bounds_[(size_t) c], bounds_[(size_t) c + 1], err)) return false;
                }
            } else {
                const int end = split_at_ > 0 ? split_at_ : g.n_layers;
                if (!reserve_block(*gg, o, 0, end, err)) return false;
                if (split_at_ > 0) {
                    const core::OnDevice on(req.gpus.cards[1].device);
                    if (!reserve_block(*gg, o, split_at_, g.n_layers, err)) return false;
                }
            }
            if (split_at_ == 0 && req.gpus.cards.size() > 1 && !plan_stage(*gg, g, req.gpus, err)) return false;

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

            dense::Weights peer_w;
            std::vector<dense::Weights> chain_w(many ? bounds_.size() - 1 : 0);
            for (int il = 0; il < g.n_layers; ++il) {
                dense::Layer L, P;
                L.kind = P.kind = g.kinds[(size_t) il];
                int owner = 0;
                if (many) {
                    const int nc = (int) bounds_.size() - 1;
                    while (owner + 1 < nc && il >= bounds_[(size_t) owner + 1]) ++owner;
                } else if (split_at_ > 0 && il >= split_at_) {
                    owner = 1;
                }
                if (owner == 0) {
                    if (!layer(*gg, g, il, L, err)) return false;
                } else {
                    const uint64_t before = dev_bytes_;
                    {
                        const core::OnDevice on(req.gpus.cards[(size_t) owner].device);
                        if (!layer(*gg, g, il, P, err)) return false;
                    }
                    peer_bytes_ += dev_bytes_ - before;
                    dev_bytes_ = before;
                }
                w.layers.push_back(L);
                peer_w.layers.push_back(P);
                if (many) {
                    const int nc = (int) bounds_.size() - 1;
                    for (int c = 1; c < nc; ++c) {
                        dense::Layer E;
                        E.kind = g.kinds[(size_t) il];
                        chain_w[(size_t) c].layers.push_back(c == owner ? P : E);
                    }
                }
            }

            dense::Weights stage_w;
            if (stage_.device >= 0) {
                const uint64_t before = dev_bytes_;
                {
                    const core::OnDevice on(stage_.device);
                    queue_to_ = &stage_plan_;
                    for (int il = 0; il < g.n_layers; ++il) {
                        dense::Layer L;
                        L.kind = g.kinds[(size_t) il];
                        if (il >= stage_.lo && !layer(*gg, g, il, L, err)) return false;
                        stage_w.layers.push_back(L);
                    }
                }
                queue_to_ = &plan_;
                dev_bytes_ = before;
            }
            {   // The drafter belongs only to the main card, after both layer passes.
                const core::OnDevice on(main_dev);
                queue_to_ = &plan_;
                if (want_block && !block_drafter(*gg, w.dflash, H, g.n_layers, o.max_context, err)) return false;
                drafter_loaded_ = want_block;
            }

            o.layer_end = split_at_;
            const auto main_block = blocks_.find(main_dev);
            o.gpu_weight_bytes = main_block == blocks_.end() ? 0 : main_block->second.size;

            size_t free_b = 0, total_b = 0;
            {
                const core::OnDevice on(main_dev);
                basalt::core::gpu_mem_info(&free_b, &total_b);
            }
            const int main_end = split_at_ > 0 ? split_at_ : g.n_layers;
            const uint64_t full_s = dense::session_bytes(g, o.max_context, false, o.kv_format(), o.kv_resident, 0, main_end);
            const uint64_t block_s = dense::block_session_bytes(g, w.dflash);
            const uint64_t slots = o.kv_pool ? 1 : (uint64_t) o.sessions;
            const int effective_chunk = o.prompt_chunk > 0 ? o.prompt_chunk : dense::kChunk;
            uint64_t handoff = 0;
            if (req.gpus.cards.size() > 1)
                handoff = split_at_ > 0 ? dense::stage_main_bytes(g, w.dflash, effective_chunk)
                                        : dense::prompt_split_main_bytes(g, w.dflash, o.max_context, effective_chunk);
            const int shared_chunk = req.gpus.cards.size() > 1 ? effective_chunk : 0;
            const uint64_t need_b = dense::shared_bytes(g, o.max_context, o.sessions, o.kv_format(), o.kv_resident, shared_chunk) +
                                    slots * (full_s + block_s) + reserve_ + kMargin + handoff;
            if (need_b > free_b) {
                err = "museglimmer: " + std::to_string(o.sessions) + " session(s) of " + std::to_string((long long) o.max_context) +
                      " cells need " + std::to_string((unsigned long long) (need_b >> 20)) + " MiB, " +
                      std::to_string((unsigned long long) (free_b >> 20)) + " MiB are free; lower --max-context or --max-running";
                return false;
            }
            basalt::log::info("basalt museglimmer", "%zu tensors, %.2f GiB on the GPU, %.2f GiB of embedding in page-locked RAM; context %lld",
                              n_tensors_, (double) dev_bytes_ / 1073741824.0, (double) embedding_bytes / 1073741824.0,
                              (long long) o.max_context);
            if (split_at_ > 0 && !many)
                basalt::log::info("basalt museglimmer", "layer split: %.2f GiB of layers %d-%d on CUDA%d",
                                  (double) peer_bytes_ / 1073741824.0, split_at_, g.n_layers - 1, req.gpus.cards[1].device);

            model_ = dense::make_model(g, w, o, err);
            if (!model_) return false;
            if (many) {
                std::vector<int> devs;
                devs.reserve(req.gpus.cards.size());
                for (const model::GpuCards::Card& c : req.gpus.cards) devs.push_back(c.device);
                if (!dense::attach_split_chain(*model_, devs.data(), bounds_.data(), chain_w.data(), (int) devs.size(), err)) return false;
            } else if (split_at_ > 0 && !dense::attach_split(*model_, req.gpus.cards[1].device, split_at_, peer_w, err)) {
                return false;
            }
            if (stage_.device >= 0 && !plan_stage_memory(stage_w, err)) return false;
        }
        reads.append(plan_);
        if (stage_.device >= 0) reads.append(stage_plan_);
        return true;
    }

    // Where the layers go with more than one card: split cuts them by the shares; peer keeps every layer on the main card
    // and gives the second card the last layers of a long prompt.
    bool plan_cards(const GgufFile& gg, const dense::Geometry& g, const dense::Options& o, const dense::BlockDrafter& bd,
                    const model::LoadRequest& req, std::string& err) {
        gg_ = &gg;
        geo_ = &g;
        opt_ = &o;
        bd_ = &bd;
        req_ = &req;
        if (o.kv_fp4 || o.kv_k8v5) {   // only fp16 and int8 cells move between cards
            err = std::string("gpu-mode ") + (req.gpus.mode == program::GpuMode::Split ? "split" : "peer") + ": --kv " +
                  (o.kv_fp4 ? "nvfp4" : "k8v5") +
                  " keeps every cell on the main card, and the stage and the layer cut move fp16 and int8 cells; "
                  "use one card (gpu 0) or --kv int8";
            return false;
        }
        if (req.gpus.mode == program::GpuMode::Split) return split_open(req.gpus, err);
        if (req.gpus.cards.size() > 2) {
            err = "gpu-mode peer: Muse Glimmer 1.5 takes at most 2 cards";
            return false;
        }
        for (size_t i = 0; i < req.gpus.cards.size(); ++i)
            for (size_t j = i + 1; j < req.gpus.cards.size(); ++j)
                if (req.gpus.cards[i].device == req.gpus.cards[j].device) {
                    err = "gpu-mode peer: Muse Glimmer 1.5 needs distinct CUDA devices";
                    return false;
                }
        for (int il = 0; il < g.n_layers; ++il) {
            const int w = dense::layer_sliding_window(g, il);
            if (w > 0 && dense::layer_cache_cells(g, il, o.max_context) < o.max_context) {
                err = "gpu-mode peer: sliding-window attention needs --max-context at most " +
                      std::to_string((long long) w + kernels::kGqaMaxWindow) +
                      " (the sliding window plus one attention tile); use gpu-mode split for longer contexts";
                return false;
            }
        }
        const model::SplitSpec s = split_spec(req.gpus);
        uint64_t all = s.fixed[0];
        for (uint64_t b : s.layer) all += b;
        if (all > s.room[0]) {
            err = "gpu-mode peer: Muse Glimmer 1.5 and its cells need " + model::gib(all) + " on " + req.gpus.cards[0].label + ", " +
                  model::gib(s.room[0]) + " free; use gpu-mode split or lower --max-context or --max-running";
            return false;
        }
        if (dense::resident_cells(o.max_context, o.kv_resident) < o.max_context) {
            err = "gpu-mode peer: " + req.gpus.cards[1].label +
                  " would read nothing: K/V streaming (--kv-resident) keeps part of the cache in RAM";
            return false;
        }
        const int chunk = o.prompt_chunk > 0 ? o.prompt_chunk : dense::kChunk;
        if (dense::prompt_split_main_bytes(g, bd, o.max_context, chunk) == 0) {
            err = "gpu-mode peer: " + req.gpus.cards[1].label + " would read nothing: a context of " +
                  std::to_string((long long) o.max_context) + " holds no prompt that a second card would read; raise --max-context";
            return false;
        }
        return peer_open(req.gpus, err);
    }

    // ---- gpu-mode split (SplitHooks)
    model::SplitSpec split_spec(const model::GpuCards& c) const override {
        std::vector<int> devices;
        devices.reserve(c.cards.size());
        for (const model::GpuCards::Card& card : c.cards) devices.push_back(card.device);
        return plan_pack(*gg_, *geo_, *opt_, *bd_, devices, vram_reserve(*req_).mib);
    }

    bool split_place(const model::SplitCut& cut, const std::vector<int>& devices, std::string& err) override {
        if (devices.size() < 2) {
            err = "Muse Glimmer 1.5 layer split needs two or more CUDA devices";
            return false;
        }
        for (size_t i = 0; i < devices.size(); ++i)
            for (size_t j = i + 1; j < devices.size(); ++j)
                if (devices[i] == devices[j]) {
                    err = "Muse Glimmer 1.5 layer split needs distinct CUDA devices (--diag-gpu-same is not supported)";
                    return false;
                }
        split_at_ = cut.first[1];
        split_need_ = cut.need;
        bounds_.clear();
        if (devices.size() > 2) {
            bounds_.assign(cut.first.begin(), cut.first.end());
            bounds_.push_back(geo_->n_layers);
        }
        std::string line = "layer split:";
        for (size_t i = 0; i < devices.size(); ++i) {
            const int end = i + 1 < cut.first.size() ? cut.first[i + 1] : geo_->n_layers;
            char buf[96];
            std::snprintf(buf, sizeof buf, " layers %d-%d (%.2f GiB) on CUDA%d%s", cut.first[i], end - 1,
                          (double) cut.need[i] / 1073741824.0, devices[i], i + 1 == devices.size() ? "" : ",");
            line += buf;
        }
        basalt::log::info("basalt museglimmer", "%s", line.c_str());
        return true;
    }

    std::string split_part(size_t card) const override {
        return std::string(card == 0 ? (drafter_loaded_ ? "head, drafter, " : "head, ") : "") +
               "their cells and state (" + model::gib(split_need_[card]) + ")";
    }

    // ---- gpu-mode peer (PeerHooks): the second card reads the last layers of a long prompt
    bool peer_card(size_t, int, std::string&) override { return true; }

    uint64_t peer_room(size_t card) const override {
        const uint64_t free = req_->gpus.cards[card].free;
        const uint64_t keep = kMargin + ((uint64_t) std::max(req_->peer_reserve_mib, 128) << 20);
        return free > keep ? free - keep : 0;
    }

    model::PeerSpec peer_spec() const override {
        model::PeerSpec s;
        s.stage_layers = geo_->n_layers;
        s.stage_lo = std::max(0, geo_->n_layers - dense::kPromptSplitLayers);
        return s;
    }

    bool peer_place(const model::PeerPlacement& p, std::string& err) override {
        if (p.stage_first.size() < 2) {
            err = "gpu-mode peer: no prompt stage was placed";
            return false;
        }
        stage_lo_ = p.stage_first[1];
        return true;
    }

    std::string peer_main() const override { return "every layer and its cells"; }

    // The stage's one block on the second card, from the cut the share gave (stage_lo_).
    bool plan_stage(const GgufFile& gg, const dense::Geometry& g, const model::GpuCards& gpus, std::string& err) {
        const int dev = gpus.cards[1].device;
        uint64_t bytes = 0;
        for (const TensorInfo& t : gg.tensors()) {
            if (!t.name.starts_with("blk.")) continue;
            const int il = std::atoi(t.name.c_str() + 4);
            if (il >= stage_lo_ && il < g.n_layers) bytes += weight_bytes(t);
        }
        {
            const core::OnDevice on(dev);
            size_t free_b = 0, total_b = 0;
            basalt::core::gpu_mem_info(&free_b, &total_b);
            const uint64_t keep = kMargin + ((uint64_t) std::max(req_->peer_reserve_mib, 128) << 20);
            if (bytes + keep > free_b) {
                err = "gpu-mode peer: " + gpus.cards[1].label + " has no room for the prompt layers: needs " +
                      std::to_string((unsigned long long) (bytes >> 20)) + " MiB, " +
                      std::to_string((unsigned long long) (free_b >> 20)) + " MiB are free";
                return false;
            }
            if (!reserve_block(gg, dense::Options{}, stage_lo_, g.n_layers, err)) {
                err = "gpu-mode peer: " + gpus.cards[1].label + " has no room for the prompt layers: " + err;
                return false;
            }
        }
        stage_ = core::PromptStage{dev, stage_lo_, g.n_layers, core::StageHome::Card, bytes};
        return true;
    }

    bool plan_stage_memory(const dense::Weights& sw, std::string& err) {
        if (dense::plan_prompt_split(*model_, stage_.device, stage_.lo, sw, err)) return true;
        err = "gpu-mode peer: " + err;
        return false;
    }

    // layer il's weights (on the current device), in the pack's original tensor order
    bool layer(const GgufFile& gg, const dense::Geometry& g, int il, dense::Layer& L, std::string& err) {
        const int H = g.n_embd;
        const int AQ = g.n_head * g.head_dim, KV = g.n_kv * g.head_dim;
        L.kind = g.kinds[(size_t) il];
        const std::string p = "blk." + std::to_string(il) + ".";
        L.attn_norm = floats(gg, p + "attn_norm.weight", H, err);
        L.ffn_norm = floats(gg, p + "ffn_norm.weight", H, err);
        L.attn_post_norm = floats(gg, p + "post_attention_norm.weight", H, err);
        L.ffn_post_norm = floats(gg, p + "post_ffw_norm.weight", H, err);
        L.q_norm = floats(gg, p + "attn_q_norm.weight", g.head_dim, err);
        L.k_norm = floats(gg, p + "attn_k_norm.weight", g.head_dim, err);
        if (!L.attn_norm || !L.ffn_norm || !L.attn_post_norm || !L.ffn_post_norm || !L.q_norm || !L.k_norm) return false;
        if (!linear(gg, p + "attn_q", 2 * AQ, H, L.q, err) || !linear(gg, p + "attn_k", KV, H, L.k, err) ||
            !linear(gg, p + "attn_v", KV, H, L.v, err) || !linear(gg, p + "attn_output", H, AQ, L.o, err) ||
            !linear(gg, p + "ffn_gate", g.n_ff, H, L.gate, err) || !linear(gg, p + "ffn_up", g.n_ff, H, L.up, err) ||
            !linear(gg, p + "ffn_down", H, g.n_ff, L.down, err))
            return false;
        return true;
    }

    // the pack's DFlash 2 block drafter (dflash.* tensors, museglimmer.dflash.* metadata)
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

    // One allocation on the current device for the tensors the load places there (on_card's), carved by take().
    bool reserve_block(const GgufFile& gg, const dense::Options& o, int lo, int hi, std::string& err) {
        uint64_t bytes = 0;
        for (const TensorInfo& t : gg.tensors()) {
            if (!on_card(t.name, o, lo, hi)) continue;
            if (tensor_payload_bytes(t) == 0) {
                err = "museglimmer: " + t.name + " has an unsupported shape or type";
                return false;
            }
            bytes += weight_bytes(t);
        }
        int dev = 0;
        cudaGetDevice(&dev);
        Block& b = blocks_[dev];
        if (cudaMalloc((void**) &b.base, bytes) != cudaSuccess) {
            (void) cudaGetLastError();
            blocks_.erase(dev);
            err = "museglimmer: out of device memory for " + std::to_string((unsigned long long) (bytes >> 20)) +
                  " MiB of weights on CUDA" + std::to_string(dev);
            return false;
        }
        b.size = bytes;
        b.used = 0;
        return true;
    }

    // `bytes` of the current device's block (256-byte aligned)
    void* take(uint64_t bytes, const std::string& name, std::string& err) {
        int dev = 0;
        cudaGetDevice(&dev);
        const auto it = blocks_.find(dev);
        const uint64_t need_bytes = (bytes + 255) & ~(uint64_t) 255;
        if (it == blocks_.end() || it->second.used > it->second.size || need_bytes > it->second.size - it->second.used) {
            err = "museglimmer: " + name + " does not fit the weights' block on CUDA" + std::to_string(dev);
            return nullptr;
        }
        void* d = it->second.base + it->second.used;
        it->second.used += need_bytes;
        ++n_tensors_;
        return d;
    }

    void* upload(const GgufFile& gg, const TensorInfo& t, std::string& err) {
        const uint64_t bytes = tensor_payload_bytes(t);
        void* d = take(bytes, t.name, err);
        if (!d) return nullptr;
        queue(gg, t, d);
        dev_bytes_ += bytes;
        return d;
    }

    // `t`'s bytes to device memory `dst` on the current device, read in the start's one pass
    void queue(const GgufFile& gg, const TensorInfo& t, void* dst) {
        core::LoadItem it;
        it.file = queue_to_ == &plan_ ? plan_file_ : stage_file_;
        it.off = gg.data_start() + t.offset;
        it.bytes = tensor_payload_bytes(t);
        it.dev = dst;
        cudaGetDevice(&it.device);
        queue_to_->add(it);
    }

    model::ModelDesc desc_;
    dense::ModelPtr model_;
    std::map<std::string, TensorInfo> tensors_;
    struct Block {
        uint8_t* base = nullptr;
        uint64_t size = 0, used = 0;
    };
    std::map<int, Block> blocks_;        // per CUDA device: its weights, one allocation
    size_t n_tensors_ = 0;
    uint64_t dev_bytes_ = 0, peer_bytes_ = 0;
    void* embd_ = nullptr;
    core::LoadPlan plan_;                // the model's reads, for the start's one pass
    core::LoadPlan stage_plan_;          // the prompt split's, joined once its stage's memory is held
    core::LoadPlan* queue_to_ = &plan_;
    int plan_file_ = 0, stage_file_ = 0;
    uint64_t reserve_ = 0;
    int split_at_ = 0;                   // the first layer on the second card (0: no split)
    std::vector<uint64_t> split_need_;   // the split's bytes on each card, as the cut counted them
    std::vector<int> bounds_;            // 0 .. n_layers when three or more cards run layers (empty: one card, or two)
    core::PromptStage stage_;            // the prompt split's stage (device -1: none)
    int stage_lo_ = 0;                   // its first layer, as the share cut it
    int main_dev_ = 0;                   // the card that owns the head, drafter and sessions
    bool drafter_loaded_ = false;
    // what the hooks read while a start plans its cards
    const GgufFile* gg_ = nullptr;
    const dense::Geometry* geo_ = nullptr;
    const dense::Options* opt_ = nullptr;
    const dense::BlockDrafter* bd_ = nullptr;
    const model::LoadRequest* req_ = nullptr;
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
    bool pooled_slots(const program::CommonOptions& o) const override {
        (void) o;
        return false;   // sliding-window layers keep their own ring caches, not a shared KV pool
    }

    // with a second card (a peer's prompt split or a layer split) a prompt reads alone
    bool reads_beside(const program::CommonOptions& o) const override {
        return o.gpu_mode.find_first_not_of(" \t") == std::string::npos;
    }
    int quality_window() const override { return 0; }
    program::GpuModes gpu_modes() const override { return {2, 8, 0}; }   // peer: one prompt stage; split: up to 8 cards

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
