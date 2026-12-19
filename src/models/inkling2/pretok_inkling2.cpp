// src/models/inkling2/pretok_inkling2.cpp - the Inkling2 name for the shared o200k pre-tokenizer.
#include "models/inkling2/adapter.hpp"

#include "unicode_flags.hpp"

namespace basalt::models::inkling2 {

void pretok_inkling2(const char* text, size_t size, std::vector<size_t>& ends) {
    program::tokenizer::pretok_o200k(text, size, ends);
}

}  // namespace basalt::models::inkling2
