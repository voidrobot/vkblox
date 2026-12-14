// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 void (voidrobot)

#pragma once

#include "qublox/vulkan/vk_context.hpp"

#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

namespace qublox::vk {

// Fixed chunk geometry for BDA-backed dynamic voxel pools.
// Every pool keeps per-chunk size <= 64 MiB (within Adreno A623 128 MiB maxStorageBufferRange)
// while scaling up to 128 chunks = 1,048,576 blocks (~400 m x 400 m at 0.05 m voxel size).
constexpr uint32_t kBlocksPerChunk = 8192u;
constexpr uint32_t kChunkShift = 13u;
constexpr uint32_t kChunkMask = kBlocksPerChunk - 1u;
constexpr uint32_t kMaxChunks = 128u;
constexpr uint32_t kMaxTotalBlocks = kBlocksPerChunk * kMaxChunks;

// Dynamically growable slab pool backed by Vulkan 1.2 buffer device addresses (BDA).
// Appends new chunks without moving or copying existing chunks; updates a tiny GPU pointer table.
class PagedSlabPool {
 public:
  PagedSlabPool() = default;

  PagedSlabPool(const VulkanContext& ctx, size_t block_bytes,
                uint32_t initial_blocks = kBlocksPerChunk) {
    init(ctx, block_bytes, initial_blocks);
  }

  ~PagedSlabPool() { destroy(); }

  PagedSlabPool(const PagedSlabPool&) = delete;
  PagedSlabPool& operator=(const PagedSlabPool&) = delete;

  void init(const VulkanContext& ctx, size_t block_bytes,
            uint32_t initial_blocks = kBlocksPerChunk) {
    destroy();
    ctx_ = &ctx;
    block_bytes_ = block_bytes;
    if (block_bytes_ == 0) {
      throw std::invalid_argument("PagedSlabPool block_bytes must be > 0.");
    }
    const uint64_t chunk_bytes = static_cast<uint64_t>(kBlocksPerChunk) * block_bytes_;
    const uint64_t max_range = ctx_->device_info().max_storage_buffer_range;
    if (max_range > 0 && chunk_bytes > max_range) {
      throw std::runtime_error("PagedSlabPool chunk size (" + std::to_string(chunk_bytes) +
                               " B) exceeds device maxStorageBufferRange (" +
                               std::to_string(max_range) + " B).");
    }

    buf_chunk_ptrs_ = ctx_->create_storage_buffer(
        static_cast<VkDeviceSize>(kMaxChunks) * sizeof(uint64_t), true, false);
    std::memset(buf_chunk_ptrs_.mapped, 0, static_cast<size_t>(buf_chunk_ptrs_.size));

    ensure_capacity(initial_blocks == 0 ? kBlocksPerChunk : initial_blocks);
  }

  void destroy() {
    if (ctx_ == nullptr) {
      return;
    }
    for (auto& chunk : chunks_) {
      ctx_->destroy_buffer(chunk);
    }
    chunks_.clear();
    if (buf_chunk_ptrs_.handle != VK_NULL_HANDLE) {
      ctx_->destroy_buffer(buf_chunk_ptrs_);
    }
    ctx_ = nullptr;
    block_bytes_ = 0;
  }

  // Ensures the pool can hold at least min_blocks slots. Returns true if new chunks were allocated.
  bool ensure_capacity(uint32_t min_blocks) {
    if (ctx_ == nullptr) {
      throw std::runtime_error("PagedSlabPool::ensure_capacity called before init().");
    }
    if (min_blocks == 0) {
      return false;
    }
    if (min_blocks > kMaxTotalBlocks) {
      throw std::runtime_error("PagedSlabPool capacity exceeded hard limit of " +
                               std::to_string(kMaxTotalBlocks) + " blocks (" +
                               std::to_string(kMaxChunks) + " chunks).");
    }
    const uint32_t needed_chunks = (min_blocks + kBlocksPerChunk - 1u) >> kChunkShift;
    if (needed_chunks > kMaxChunks) {
      throw std::runtime_error("PagedSlabPool needed_chunks exceeds kMaxChunks (" +
                               std::to_string(kMaxChunks) + ").");
    }
    if (needed_chunks <= chunks_.size()) {
      return false;
    }

    auto* ptrs = static_cast<uint64_t*>(buf_chunk_ptrs_.mapped);
    const VkDeviceSize chunk_bytes = static_cast<VkDeviceSize>(kBlocksPerChunk) * block_bytes_;
    while (chunks_.size() < needed_chunks) {
      Buffer chunk = ctx_->create_storage_buffer(chunk_bytes, true, true);
      std::memset(chunk.mapped, 0, static_cast<size_t>(chunk.size));
      const size_t idx = chunks_.size();
      ptrs[idx] = chunk.device_address;
      chunks_.push_back(chunk);
    }
    return true;
  }

  uint32_t chunk_count() const { return static_cast<uint32_t>(chunks_.size()); }
  uint32_t capacity_blocks() const {
    return static_cast<uint32_t>(chunks_.size()) * kBlocksPerChunk;
  }
  size_t block_bytes() const { return block_bytes_; }
  const Buffer& chunk_ptrs_buffer() const { return buf_chunk_ptrs_; }
  bool initialized() const { return ctx_ != nullptr; }

  void* slot_raw_ptr(uint32_t slot) const {
    const uint32_t chunk_idx = slot >> kChunkShift;
    const uint32_t local_slot = slot & kChunkMask;
    if (chunk_idx >= chunks_.size()) {
      throw std::out_of_range("PagedSlabPool::slot_raw_ptr slot out of range.");
    }
    auto* base = static_cast<uint8_t*>(chunks_[chunk_idx].mapped);
    return base + static_cast<size_t>(local_slot) * block_bytes_;
  }

  template <typename T>
  T* slot_ptr(uint32_t slot) const {
    return static_cast<T*>(slot_raw_ptr(slot));
  }

  void zero_slot(uint32_t slot) const {
    if (slot < capacity_blocks()) {
      std::memset(slot_raw_ptr(slot), 0, block_bytes_);
    }
  }

  void zero_all() const {
    for (const auto& chunk : chunks_) {
      std::memset(chunk.mapped, 0, static_cast<size_t>(chunk.size));
    }
  }

 private:
  const VulkanContext* ctx_ = nullptr;
  size_t block_bytes_ = 0;
  std::vector<Buffer> chunks_;
  Buffer buf_chunk_ptrs_{};
};

}  // namespace qublox::vk
