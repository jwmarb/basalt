// src/models/museglimmer/adapter.hpp - the Muse Glimmer dense-adapter entry point.
#pragma once

#include "basalt/model/adapter.hpp"

#include <memory>

namespace basalt::models::museglimmer {

std::unique_ptr<model::ModelAdapter> make_adapter();

}  // namespace basalt::models::museglimmer
