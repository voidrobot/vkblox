// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 void (voidrobot)

#pragma once

#include "qublox/core/types.hpp"
#include "qublox/map/voxels.hpp"

#include <array>
#include <memory>
#include <unordered_map>
#include <vector>

namespace qublox {

template <typename VoxelType>
struct VoxelBlock {
  std::array<VoxelType, kVoxelsPerBlock> voxels{};

  const VoxelType& at(int vx, int vy, int vz) const {
    return voxels[static_cast<size_t>(linear_voxel_index(vx, vy, vz))];
  }
  VoxelType& at(int vx, int vy, int vz) {
    return voxels[static_cast<size_t>(linear_voxel_index(vx, vy, vz))];
  }
};

template <typename VoxelType>
class BlockLayer {
 public:
  explicit BlockLayer(float voxel_size_m) : voxel_size_m_(voxel_size_m) {}

  float voxel_size() const { return voxel_size_m_; }
  float block_size() const { return block_size_from_voxel_size(voxel_size_m_); }
  size_t num_blocks() const { return blocks_.size(); }

  VoxelBlock<VoxelType>* allocate_block(const Index3D& idx) {
    auto it = blocks_.find(idx);
    if (it != blocks_.end()) {
      return it->second.get();
    }
    auto block = std::make_unique<VoxelBlock<VoxelType>>();
    VoxelBlock<VoxelType>* raw = block.get();
    blocks_.emplace(idx, std::move(block));
    return raw;
  }

  VoxelBlock<VoxelType>* get_block(const Index3D& idx) {
    auto it = blocks_.find(idx);
    return (it != blocks_.end()) ? it->second.get() : nullptr;
  }

  const VoxelBlock<VoxelType>* get_block(const Index3D& idx) const {
    auto it = blocks_.find(idx);
    return (it != blocks_.end()) ? it->second.get() : nullptr;
  }

  std::vector<Index3D> get_all_block_indices() const {
    std::vector<Index3D> indices;
    indices.reserve(blocks_.size());
    for (const auto& kv : blocks_) {
      indices.push_back(kv.first);
    }
    return indices;
  }

  void clear() { blocks_.clear(); }

 private:
  float voxel_size_m_ = 0.05f;
  std::unordered_map<Index3D, std::unique_ptr<VoxelBlock<VoxelType>>, Index3DHash> blocks_;
};

using TsdfLayer = BlockLayer<TsdfVoxel>;
using ColorLayer = BlockLayer<ColorVoxel>;
using EsdfLayer = BlockLayer<EsdfVoxel>;

struct EsdfSlice2D {
  float min_x = 0.0f;
  float min_y = 0.0f;
  float voxel_size = 0.05f;
  int width = 0;
  int height = 0;
  std::vector<float> distances;  // Meters; kEsdfUnknownDistance if unobserved.

  float at(int x, int y) const {
    return distances[static_cast<size_t>(y) * static_cast<size_t>(width) + static_cast<size_t>(x)];
  }
};

}  // namespace qublox
