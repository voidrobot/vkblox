#include "qublox/gpu/vk_tsdf_mapper.hpp"

#include <algorithm>
#include <cstring>
#include <stdexcept>

namespace qublox::gpu {

namespace {

constexpr uint32_t kEmptyKey = 0xFFFFFFFFu;
constexpr uint32_t kTombstoneKey = 0xFFFFFFFEu;
constexpr uint32_t kInvalidSlot = 0xFFFFFFFFu;

struct FrameParamsGpu {
  float t_l_c_row0[4];
  float t_l_c_row1[4];
  float t_l_c_row2[4];
  float t_c_l_row0[4];
  float t_c_l_row1[4];
  float t_c_l_row2[4];
  float intrinsics[4];
  uint32_t img_info[4];
  float integ_params[4];
  float integ_params2[4];
  uint32_t map_params[4];
};

static_assert(sizeof(FrameParamsGpu) == size_t{11} * size_t{16},
              "FrameParamsGpu must be 176 bytes (std430 vec4).");

struct AllocStateGpu {
  uint32_t allocated_blocks;
  uint32_t overflow_count;
  uint32_t free_count;
  uint32_t evicted_count;
};

struct BlockMetaGpu {
  int32_t bx;
  int32_t by;
  int32_t bz;
  int32_t last_frame;
};

bool is_power_of_two(uint32_t x) {
  return x > 0u && (x & (x - 1u)) == 0u;
}

uint32_t next_power_of_two(uint32_t x) {
  if (x <= 1u) return 1u;
  uint32_t p = 1u;
  while (p < x && p < (1u << 31u)) {
    p <<= 1u;
  }
  return p;
}

constexpr uint32_t kMaxHashCapacity = 4194304u;  // 4M slots (4x kMaxTotalBlocks)
constexpr uint32_t kMaxPrefixGroups = vk::kMaxTotalBlocks / 256u;  // 4096 groups

}  // namespace

VulkanTsdfMapper::VulkanTsdfMapper(
    const vk::VulkanContext& ctx, const VulkanTsdfMapperConfig& config)
    : ctx_(ctx), config_(config) {
  hard_max_blocks_ = (config_.max_blocks == 0u)
                         ? vk::kMaxTotalBlocks
                         : std::min(config_.max_blocks, vk::kMaxTotalBlocks);
  const uint32_t init_req = (config_.initial_blocks == 0u) ? vk::kBlocksPerChunk : config_.initial_blocks;
  capacity_blocks_ = std::min(init_req, hard_max_blocks_);

  if (config_.hash_capacity > 0u) {
    if (!is_power_of_two(config_.hash_capacity) || config_.hash_capacity < capacity_blocks_ * 2u) {
      throw std::invalid_argument("hash_capacity must be power-of-two and >= 2 * initial_blocks.");
    }
    hash_capacity_ = std::min(config_.hash_capacity, kMaxHashCapacity);
  } else {
    hash_capacity_ = std::min(next_power_of_two(std::max(capacity_blocks_ * 4u, 32768u)),
                              kMaxHashCapacity);
  }

  // Create compute pipelines
  pipe_prefix_block_ = ctx_.create_compute_pipeline(
      vk::resolve_shader_path("primitives/prefix_sum_block.comp.spv"), 3, sizeof(uint32_t));
  pipe_prefix_add_ = ctx_.create_compute_pipeline(
      vk::resolve_shader_path("primitives/prefix_sum_add.comp.spv"), 2, sizeof(uint32_t));
  pipe_compact_ = ctx_.create_compute_pipeline(
      vk::resolve_shader_path("primitives/stream_compact.comp.spv"), 3, sizeof(uint32_t));
  pipe_raycast_alloc_ = ctx_.create_compute_pipeline(
      vk::resolve_shader_path("integrators/raycast_alloc.comp.spv"), 8, 0);
  pipe_mark_visible_ = ctx_.create_compute_pipeline(
      vk::resolve_shader_path("hash/hash_mark_visible.comp.spv"), 5, 3 * sizeof(uint32_t));
  pipe_tsdf_integrate_ = ctx_.create_compute_pipeline(
      vk::resolve_shader_path("integrators/tsdf_integrate.comp.spv"), 6, 0);
  pipe_color_integrate_ = ctx_.create_compute_pipeline(
      vk::resolve_shader_path("integrators/color_integrate.comp.spv"), 8, 0);
  pipe_block_decay_ = ctx_.create_compute_pipeline(
      vk::resolve_shader_path("hash/block_decay.comp.spv"), 7, 32);
  pipe_hash_rehash_ = ctx_.create_compute_pipeline(
      vk::resolve_shader_path("hash/hash_rehash.comp.spv"), 5, 2 * sizeof(uint32_t));

  // Pre-allocate UMA buffers
  const VkDeviceSize max_pixels =
      static_cast<VkDeviceSize>(config_.max_image_width) * config_.max_image_height;
  buf_depth_ = ctx_.create_storage_buffer(max_pixels * sizeof(float), true);
  buf_color_ = ctx_.create_storage_buffer(max_pixels * sizeof(uint32_t), true);
  buf_mask_ = ctx_.create_storage_buffer(((max_pixels + 3ull) / 4ull) * sizeof(uint32_t), true);
  buf_frame_params_ = ctx_.create_storage_buffer(sizeof(FrameParamsGpu), true);

  buf_hash_keys_ = ctx_.create_storage_buffer(hash_capacity_ * sizeof(uint32_t), true);
  buf_hash_values_ = ctx_.create_storage_buffer(hash_capacity_ * sizeof(uint32_t), true);
  buf_hash_touched_ = ctx_.create_storage_buffer(hash_capacity_ * sizeof(uint32_t), true);
  buf_rehash_state_ = ctx_.create_storage_buffer(2u * sizeof(uint32_t), true);
  buf_block_meta_ = ctx_.create_storage_buffer(capacity_blocks_ * sizeof(BlockMetaGpu), true);
  buf_alloc_state_ = ctx_.create_storage_buffer(sizeof(AllocStateGpu), true);
  buf_free_slots_ = ctx_.create_storage_buffer(capacity_blocks_ * sizeof(uint32_t), true);

  buf_visible_flags_ = ctx_.create_storage_buffer(capacity_blocks_ * sizeof(uint32_t), true);
  buf_visible_offsets_ = ctx_.create_storage_buffer(capacity_blocks_ * sizeof(uint32_t), true);
  buf_visible_slots_ = ctx_.create_storage_buffer(capacity_blocks_ * sizeof(uint32_t), true);
  buf_block_sums_ = ctx_.create_storage_buffer(kMaxPrefixGroups * sizeof(uint32_t), true);
  buf_block_sum_offsets_ = ctx_.create_storage_buffer(kMaxPrefixGroups * sizeof(uint32_t), true);
  buf_dummy_sum_ = ctx_.create_storage_buffer(sizeof(uint32_t), true);

  tsdf_pool_.init(ctx_, kVoxelsPerBlock * sizeof(TsdfVoxel), capacity_blocks_);
  color_pool_.init(ctx_, kVoxelsPerBlock * sizeof(ColorVoxel), capacity_blocks_);

  mesh_dirty_flags_.assign(capacity_blocks_, 0u);
  reset();
}

VulkanTsdfMapper::~VulkanTsdfMapper() {
  color_pool_.destroy();
  tsdf_pool_.destroy();
  ctx_.destroy_buffer(buf_dummy_sum_);
  ctx_.destroy_buffer(buf_block_sum_offsets_);
  ctx_.destroy_buffer(buf_block_sums_);
  ctx_.destroy_buffer(buf_visible_slots_);
  ctx_.destroy_buffer(buf_visible_offsets_);
  ctx_.destroy_buffer(buf_visible_flags_);
  ctx_.destroy_buffer(buf_free_slots_);
  ctx_.destroy_buffer(buf_alloc_state_);
  ctx_.destroy_buffer(buf_block_meta_);
  ctx_.destroy_buffer(buf_rehash_state_);
  ctx_.destroy_buffer(buf_hash_touched_);
  ctx_.destroy_buffer(buf_hash_values_);
  ctx_.destroy_buffer(buf_hash_keys_);
  ctx_.destroy_buffer(buf_frame_params_);
  ctx_.destroy_buffer(buf_mask_);
  ctx_.destroy_buffer(buf_color_);
  ctx_.destroy_buffer(buf_depth_);

  ctx_.destroy_compute_pipeline(pipe_hash_rehash_);
  ctx_.destroy_compute_pipeline(pipe_block_decay_);
  ctx_.destroy_compute_pipeline(pipe_color_integrate_);
  ctx_.destroy_compute_pipeline(pipe_tsdf_integrate_);
  ctx_.destroy_compute_pipeline(pipe_mark_visible_);
  ctx_.destroy_compute_pipeline(pipe_raycast_alloc_);
  ctx_.destroy_compute_pipeline(pipe_compact_);
  ctx_.destroy_compute_pipeline(pipe_prefix_add_);
  ctx_.destroy_compute_pipeline(pipe_prefix_block_);
}

void VulkanTsdfMapper::reset() {
  frame_id_ = 0u;
  last_visible_count_ = 0u;
  last_evicted_slots_.clear();
  std::fill(mesh_dirty_flags_.begin(), mesh_dirty_flags_.end(), 0u);

  auto* keys = static_cast<uint32_t*>(buf_hash_keys_.mapped);
  auto* vals = static_cast<uint32_t*>(buf_hash_values_.mapped);
  std::fill_n(keys, hash_capacity_, kEmptyKey);
  std::fill_n(vals, hash_capacity_, kInvalidSlot);
  std::memset(buf_hash_touched_.mapped, 0, buf_hash_touched_.size);
  std::memset(buf_block_meta_.mapped, 0, buf_block_meta_.size);
  std::memset(buf_alloc_state_.mapped, 0, buf_alloc_state_.size);
  tsdf_pool_.zero_all();
  color_pool_.zero_all();
}

bool VulkanTsdfMapper::rehash_table(uint32_t new_hash_capacity) {
  new_hash_capacity = std::min(next_power_of_two(new_hash_capacity), kMaxHashCapacity);
  if (new_hash_capacity <= hash_capacity_) {
    return false;
  }

  vk::Buffer new_keys{};
  vk::Buffer new_vals{};
  vk::Buffer new_touched{};
  try {
    new_keys = ctx_.create_storage_buffer(new_hash_capacity * sizeof(uint32_t), true);
    new_vals = ctx_.create_storage_buffer(new_hash_capacity * sizeof(uint32_t), true);
    new_touched = ctx_.create_storage_buffer(new_hash_capacity * sizeof(uint32_t), true);

    std::fill_n(static_cast<uint32_t*>(new_keys.mapped), new_hash_capacity, kEmptyKey);
    std::fill_n(static_cast<uint32_t*>(new_vals.mapped), new_hash_capacity, kInvalidSlot);
    std::memset(new_touched.mapped, 0, new_touched.size);
    std::memset(buf_rehash_state_.mapped, 0, buf_rehash_state_.size);

    const uint32_t pc[2] = {hash_capacity_, new_hash_capacity - 1u};
    ctx_.dispatch_sync(
        pipe_hash_rehash_,
        {&buf_hash_keys_, &buf_hash_values_, &new_keys, &new_vals, &buf_rehash_state_},
        pc,
        sizeof(pc),
        (hash_capacity_ + 255u) / 256u);

    const auto* rehash_state = static_cast<const uint32_t*>(buf_rehash_state_.mapped);
    if (rehash_state[1] > 0u) {
      throw std::runtime_error(
          "GPU hash_rehash overflow (" + std::to_string(rehash_state[1]) + " entries dropped).");
    }
  } catch (...) {
    ctx_.destroy_buffer(new_touched);
    ctx_.destroy_buffer(new_vals);
    ctx_.destroy_buffer(new_keys);
    throw;
  }

  ctx_.destroy_buffer(buf_hash_keys_);
  ctx_.destroy_buffer(buf_hash_values_);
  ctx_.destroy_buffer(buf_hash_touched_);

  buf_hash_keys_ = new_keys;
  buf_hash_values_ = new_vals;
  buf_hash_touched_ = new_touched;
  hash_capacity_ = new_hash_capacity;
  ++rehash_count_;
  return true;
}

bool VulkanTsdfMapper::grow_capacity(uint32_t target_blocks) {
  if (capacity_blocks_ >= hard_max_blocks_) {
    return false;
  }
  uint32_t new_cap = ((target_blocks + vk::kBlocksPerChunk - 1u) >> vk::kChunkShift) << vk::kChunkShift;
  new_cap = std::min(new_cap, hard_max_blocks_);
  if (new_cap <= capacity_blocks_) {
    return false;
  }

  // Append new BDA chunks without touching existing chunk memory.
  tsdf_pool_.ensure_capacity(new_cap);
  color_pool_.ensure_capacity(new_cap);

  // Grow compact per-block metadata and scratch buffers.
  auto grow_copy_buf = [&](vk::Buffer& buf, size_t elem_bytes) {
    vk::Buffer nb = ctx_.create_storage_buffer(static_cast<VkDeviceSize>(new_cap) * elem_bytes, true);
    std::memset(nb.mapped, 0, static_cast<size_t>(nb.size));
    std::memcpy(nb.mapped, buf.mapped, static_cast<size_t>(capacity_blocks_) * elem_bytes);
    ctx_.destroy_buffer(buf);
    buf = nb;
  };

  grow_copy_buf(buf_block_meta_, sizeof(BlockMetaGpu));
  grow_copy_buf(buf_free_slots_, sizeof(uint32_t));

  ctx_.destroy_buffer(buf_visible_flags_);
  ctx_.destroy_buffer(buf_visible_offsets_);
  ctx_.destroy_buffer(buf_visible_slots_);
  buf_visible_flags_ = ctx_.create_storage_buffer(new_cap * sizeof(uint32_t), true);
  buf_visible_offsets_ = ctx_.create_storage_buffer(new_cap * sizeof(uint32_t), true);
  buf_visible_slots_ = ctx_.create_storage_buffer(new_cap * sizeof(uint32_t), true);

  mesh_dirty_flags_.resize(new_cap, 0u);
  capacity_blocks_ = new_cap;

  // Keep hash load factor <= 0.5 by doubling hash table when needed.
  if (capacity_blocks_ * 2u > hash_capacity_ && hash_capacity_ < kMaxHashCapacity) {
    rehash_table(capacity_blocks_ * 4u);
  }
  return true;
}

void VulkanTsdfMapper::upload_frame_params(
    const Camera& camera, const Transform& T_L_C, bool has_mask) const {
  const Transform T_C_L = T_L_C.inverse();
  FrameParamsGpu fp{};

  fp.t_l_c_row0[0] = T_L_C.R.m[0][0]; fp.t_l_c_row0[1] = T_L_C.R.m[0][1]; fp.t_l_c_row0[2] = T_L_C.R.m[0][2]; fp.t_l_c_row0[3] = T_L_C.t.x;
  fp.t_l_c_row1[0] = T_L_C.R.m[1][0]; fp.t_l_c_row1[1] = T_L_C.R.m[1][1]; fp.t_l_c_row1[2] = T_L_C.R.m[1][2]; fp.t_l_c_row1[3] = T_L_C.t.y;
  fp.t_l_c_row2[0] = T_L_C.R.m[2][0]; fp.t_l_c_row2[1] = T_L_C.R.m[2][1]; fp.t_l_c_row2[2] = T_L_C.R.m[2][2]; fp.t_l_c_row2[3] = T_L_C.t.z;

  fp.t_c_l_row0[0] = T_C_L.R.m[0][0]; fp.t_c_l_row0[1] = T_C_L.R.m[0][1]; fp.t_c_l_row0[2] = T_C_L.R.m[0][2]; fp.t_c_l_row0[3] = T_C_L.t.x;
  fp.t_c_l_row1[0] = T_C_L.R.m[1][0]; fp.t_c_l_row1[1] = T_C_L.R.m[1][1]; fp.t_c_l_row1[2] = T_C_L.R.m[1][2]; fp.t_c_l_row1[3] = T_C_L.t.y;
  fp.t_c_l_row2[0] = T_C_L.R.m[2][0]; fp.t_c_l_row2[1] = T_C_L.R.m[2][1]; fp.t_c_l_row2[2] = T_C_L.R.m[2][2]; fp.t_c_l_row2[3] = T_C_L.t.z;

  fp.intrinsics[0] = camera.fx;
  fp.intrinsics[1] = camera.fy;
  fp.intrinsics[2] = camera.cx;
  fp.intrinsics[3] = camera.cy;

  fp.img_info[0] = static_cast<uint32_t>(camera.width);
  fp.img_info[1] = static_cast<uint32_t>(camera.height);
  fp.img_info[2] = static_cast<uint32_t>(std::max(1, config_.integrator.raycast_subsampling_factor));
  fp.img_info[3] = frame_id_;

  fp.integ_params[0] = config_.voxel_size_m;
  fp.integ_params[1] = config_.integrator.truncation_distance_vox * config_.voxel_size_m;
  fp.integ_params[2] = config_.integrator.min_integration_distance_m;
  fp.integ_params[3] = config_.integrator.max_integration_distance_m;

  fp.integ_params2[0] = config_.integrator.max_weight;
  fp.integ_params2[1] = config_.integrator.invalid_depth_decay_factor;
  fp.integ_params2[2] = config_.integrator.color_measurement_weight;
  fp.integ_params2[3] = 0.0f;

  fp.map_params[0] = hash_capacity_ - 1u;
  fp.map_params[1] = capacity_blocks_;
  fp.map_params[2] = static_cast<uint32_t>(config_.integrator.weighting_type);
  fp.map_params[3] = has_mask ? 1u : 0u;

  std::memcpy(buf_frame_params_.mapped, &fp, sizeof(fp));
}

void VulkanTsdfMapper::upload_mask(const MaskImage* mask, int width, int height) const {
  if (mask == nullptr || mask->empty()) {
    return;
  }
  const size_t num_pixels = static_cast<size_t>(width) * static_cast<size_t>(height);
  const size_t num_words = (num_pixels + 3u) / 4u;
  auto* dst = static_cast<uint32_t*>(buf_mask_.mapped);
  std::memset(dst, 0, num_words * sizeof(uint32_t));
  std::memcpy(dst, mask->data.data(), std::min(num_pixels, mask->data.size()));
}

uint32_t VulkanTsdfMapper::gpu_exclusive_prefix_sum(
    const vk::Buffer& in_buf,
    const vk::Buffer& out_buf,
    uint32_t count) const {
  if (count == 0u) {
    return 0u;
  }
  if (count > vk::kMaxTotalBlocks) {
    throw std::invalid_argument("gpu_exclusive_prefix_sum count exceeds kMaxTotalBlocks.");
  }

  const uint32_t num_groups = (count + 255u) / 256u;
  ctx_.dispatch_sync(
      pipe_prefix_block_,
      {&in_buf, &out_buf, &buf_block_sums_},
      &count,
      sizeof(count),
      num_groups);

  if (num_groups == 1u) {
    return *static_cast<const uint32_t*>(buf_block_sums_.mapped);
  }

  uint32_t total = 0u;
  if (num_groups <= 256u) {
    ctx_.dispatch_sync(
        pipe_prefix_block_,
        {&buf_block_sums_, &buf_block_sum_offsets_, &buf_dummy_sum_},
        &num_groups,
        sizeof(num_groups),
        1u);
    total = *static_cast<const uint32_t*>(buf_dummy_sum_.mapped);
  } else {
    // Fast UMA CPU exclusive scan over <= 4096 group sums.
    const auto* sums = static_cast<const uint32_t*>(buf_block_sums_.mapped);
    auto* offsets = static_cast<uint32_t*>(buf_block_sum_offsets_.mapped);
    for (uint32_t g = 0u; g < num_groups; ++g) {
      offsets[g] = total;
      total += sums[g];
    }
  }

  ctx_.dispatch_sync(
      pipe_prefix_add_,
      {&out_buf, &buf_block_sum_offsets_},
      &count,
      sizeof(count),
      num_groups);

  return total;
}

IntegrateStats VulkanTsdfMapper::integrate_depth(
    const DepthImage& depth,
    const Camera& camera,
    const Transform& T_L_C,
    const MaskImage* dynamic_mask) {
  if (static_cast<uint32_t>(depth.width) > config_.max_image_width ||
      static_cast<uint32_t>(depth.height) > config_.max_image_height) {
    throw std::runtime_error("Depth image dimensions exceed pre-allocated GPU buffer.");
  }

  ++frame_id_;
  const bool has_mask = (dynamic_mask != nullptr && !dynamic_mask->empty());

  // Preemptive growth before raycast_alloc when live utilization (excluding recycled free slots) >= 75%.
  auto* alloc_state_mut = static_cast<AllocStateGpu*>(buf_alloc_state_.mapped);
  const uint32_t in_use_blocks =
      alloc_state_mut->allocated_blocks -
      std::min(alloc_state_mut->allocated_blocks, alloc_state_mut->free_count);
  if (in_use_blocks >= (capacity_blocks_ * 3u) / 4u &&
      capacity_blocks_ < hard_max_blocks_) {
    grow_capacity(capacity_blocks_ + vk::kBlocksPerChunk);
  }

  upload_frame_params(camera, T_L_C, has_mask);
  std::memcpy(buf_depth_.mapped, depth.data.data(), depth.data.size() * sizeof(float));
  if (has_mask) {
    upload_mask(dynamic_mask, depth.width, depth.height);
  }

  // Pass 1: 3D DDA raycast sparse block allocation into GPU hash map (with dynamic grow + rehash retry).
  // Upstream view_calculator.cu L212-223: include border ray clamped to width-1 / height-1.
  const uint32_t stride =
      static_cast<uint32_t>(std::max(1, config_.integrator.raycast_subsampling_factor));
  const uint32_t ray_w = (static_cast<uint32_t>(depth.width) + stride - 1u) / stride +
                         ((static_cast<uint32_t>(depth.width) > 1u &&
                           ((static_cast<uint32_t>(depth.width) - 1u) % stride != 0u)) ? 1u : 0u);
  const uint32_t ray_h = (static_cast<uint32_t>(depth.height) + stride - 1u) / stride +
                         ((static_cast<uint32_t>(depth.height) > 1u &&
                           ((static_cast<uint32_t>(depth.height) - 1u) % stride != 0u)) ? 1u : 0u);
  double raycast_ms = 0.0;
  for (uint32_t attempt = 0u; attempt < 5u; ++attempt) {
    const uint32_t ovf_before = alloc_state_mut->overflow_count;
    const auto t_ray = ctx_.dispatch_sync(
        pipe_raycast_alloc_,
        {&buf_depth_, &buf_hash_keys_, &buf_hash_values_, &buf_hash_touched_,
         &buf_block_meta_, &buf_alloc_state_, &buf_free_slots_, &buf_frame_params_},
        nullptr,
        0u,
        (ray_w + 15u) / 16u,
        (ray_h + 15u) / 16u,
        1u);
    raycast_ms += (t_ray.gpu_ms >= 0.0) ? t_ray.gpu_ms : t_ray.host_ms;

    if (alloc_state_mut->overflow_count == ovf_before) {
      break;
    }

    bool expanded = false;
    if (alloc_state_mut->free_count == 0u &&
        alloc_state_mut->allocated_blocks >= capacity_blocks_ &&
        capacity_blocks_ < hard_max_blocks_) {
      expanded |= grow_capacity(capacity_blocks_ + vk::kBlocksPerChunk);
    }
    if (!expanded && hash_capacity_ < kMaxHashCapacity) {
      expanded |= rehash_table(hash_capacity_ * 2u);
    }
    if (!expanded) {
      break;
    }
    alloc_state_mut->overflow_count = ovf_before;
    upload_frame_params(camera, T_L_C, has_mask);
  }

  const auto* alloc_state = static_cast<const AllocStateGpu*>(buf_alloc_state_.mapped);
  const uint32_t allocated = std::min(alloc_state->allocated_blocks, capacity_blocks_);

  IntegrateStats stats{};
  stats.frame_id = frame_id_;
  stats.allocated_blocks = allocated;
  stats.free_blocks = alloc_state->free_count;
  stats.overflow_count = alloc_state->overflow_count;
  stats.raycast_ms = raycast_ms;

  if (allocated == 0u) {
    last_visible_count_ = 0u;
    return stats;
  }

  // Pass 2: Mark visible + Prefix-Sum + Stream Compaction.
  std::memset(buf_visible_flags_.mapped, 0, allocated * sizeof(uint32_t));
  const uint32_t num_groups = (allocated + 255u) / 256u;

  auto make_pc = [](const void* data, size_t bytes) {
    std::vector<uint8_t> out(bytes);
    std::memcpy(out.data(), data, bytes);
    return out;
  };

  uint32_t visible_count = 0u;
  double compact_ms = 0.0;
  const uint32_t mark_pc[3] = {hash_capacity_, frame_id_, capacity_blocks_};

  if (num_groups <= 256u) {
    // Fast path (<= 65,536 allocated blocks): single batched vkQueueSubmit.
    std::vector<vk::VulkanContext::BatchDispatchItem> batch;
    batch.reserve(5);
    batch.push_back({
        &pipe_mark_visible_,
        {&buf_hash_keys_, &buf_hash_values_, &buf_hash_touched_,
         &buf_visible_flags_, &buf_block_meta_},
        make_pc(mark_pc, sizeof(mark_pc)),
        (hash_capacity_ + 255u) / 256u, 1u, 1u});
    batch.push_back({
        &pipe_prefix_block_,
        {&buf_visible_flags_, &buf_visible_offsets_, &buf_block_sums_},
        make_pc(&allocated, sizeof(allocated)),
        num_groups, 1u, 1u});
    if (num_groups > 1u) {
      batch.push_back({
          &pipe_prefix_block_,
          {&buf_block_sums_, &buf_block_sum_offsets_, &buf_dummy_sum_},
          make_pc(&num_groups, sizeof(num_groups)),
          1u, 1u, 1u});
      batch.push_back({
          &pipe_prefix_add_,
          {&buf_visible_offsets_, &buf_block_sum_offsets_},
          make_pc(&allocated, sizeof(allocated)),
          num_groups, 1u, 1u});
    }
    batch.push_back({
        &pipe_compact_,
        {&buf_visible_flags_, &buf_visible_offsets_, &buf_visible_slots_},
        make_pc(&allocated, sizeof(allocated)),
        num_groups, 1u, 1u});

    const auto t_compact = ctx_.dispatch_batch_sync(batch);
    compact_ms = (t_compact.gpu_ms >= 0.0) ? t_compact.gpu_ms : t_compact.host_ms;
    visible_count = (num_groups > 1u)
                        ? *static_cast<const uint32_t*>(buf_dummy_sum_.mapped)
                        : *static_cast<const uint32_t*>(buf_block_sums_.mapped);
  } else {
    // Large-map path (> 65,536 allocated blocks, up to 1,048,576 blocks).
    std::vector<vk::VulkanContext::BatchDispatchItem> batch1;
    batch1.reserve(2);
    batch1.push_back({
        &pipe_mark_visible_,
        {&buf_hash_keys_, &buf_hash_values_, &buf_hash_touched_,
         &buf_visible_flags_, &buf_block_meta_},
        make_pc(mark_pc, sizeof(mark_pc)),
        (hash_capacity_ + 255u) / 256u, 1u, 1u});
    batch1.push_back({
        &pipe_prefix_block_,
        {&buf_visible_flags_, &buf_visible_offsets_, &buf_block_sums_},
        make_pc(&allocated, sizeof(allocated)),
        num_groups, 1u, 1u});
    const auto t1 = ctx_.dispatch_batch_sync(batch1);
    compact_ms += (t1.gpu_ms >= 0.0) ? t1.gpu_ms : t1.host_ms;

    const auto* sums = static_cast<const uint32_t*>(buf_block_sums_.mapped);
    auto* offsets = static_cast<uint32_t*>(buf_block_sum_offsets_.mapped);
    for (uint32_t g = 0u; g < num_groups; ++g) {
      offsets[g] = visible_count;
      visible_count += sums[g];
    }

    std::vector<vk::VulkanContext::BatchDispatchItem> batch2;
    batch2.reserve(2);
    batch2.push_back({
        &pipe_prefix_add_,
        {&buf_visible_offsets_, &buf_block_sum_offsets_},
        make_pc(&allocated, sizeof(allocated)),
        num_groups, 1u, 1u});
    batch2.push_back({
        &pipe_compact_,
        {&buf_visible_flags_, &buf_visible_offsets_, &buf_visible_slots_},
        make_pc(&allocated, sizeof(allocated)),
        num_groups, 1u, 1u});
    const auto t2 = ctx_.dispatch_batch_sync(batch2);
    compact_ms += (t2.gpu_ms >= 0.0) ? t2.gpu_ms : t2.host_ms;
  }

  last_visible_count_ = visible_count;
  stats.visible_blocks = visible_count;
  stats.compact_ms = compact_ms;

  if (visible_count == 0u) {
    return stats;
  }

  // Pass 3: Projective Gather TSDF integration (1 workgroup = 256 threads x 2 voxels = 1 block).
  const auto t_tsdf = ctx_.dispatch_sync(
      pipe_tsdf_integrate_,
      {&buf_depth_, &buf_mask_, &buf_visible_slots_, &buf_block_meta_,
       &tsdf_pool_.chunk_ptrs_buffer(), &buf_frame_params_},
      nullptr,
      0u,
      visible_count,
      1u,
      1u);
  stats.tsdf_ms = (t_tsdf.gpu_ms >= 0.0) ? t_tsdf.gpu_ms : t_tsdf.host_ms;

  // Mark updated slots as dirty for incremental meshing (upstream BlocksToUpdateTracker).
  const auto* vis = static_cast<const uint32_t*>(buf_visible_slots_.mapped);
  for (uint32_t i = 0u; i < visible_count; ++i) {
    const uint32_t s = vis[i];
    if (s < capacity_blocks_) {
      mesh_dirty_flags_[s] = 1u;
    }
  }
  return stats;
}

double VulkanTsdfMapper::integrate_color(
    const ColorImage& color,
    const DepthImage& depth,
    const Camera& camera,
    const Transform& T_L_C,
    const MaskImage* dynamic_mask) {
  if (last_visible_count_ == 0u || color.empty()) {
    return 0.0;
  }
  if (static_cast<uint32_t>(color.width) > config_.max_image_width ||
      static_cast<uint32_t>(color.height) > config_.max_image_height ||
      (!depth.empty() && (static_cast<uint32_t>(depth.width) > config_.max_image_width ||
                          static_cast<uint32_t>(depth.height) > config_.max_image_height))) {
    throw std::runtime_error("Input color/depth image exceeds configured max_image dimensions.");
  }
  const bool has_mask = (dynamic_mask != nullptr && !dynamic_mask->empty());
  upload_frame_params(camera, T_L_C, has_mask);
  std::memcpy(buf_color_.mapped, color.data.data(), color.data.size() * sizeof(uint32_t));
  if (!depth.data.empty()) {
    std::memcpy(buf_depth_.mapped, depth.data.data(), depth.data.size() * sizeof(float));
  }
  if (has_mask) {
    upload_mask(dynamic_mask, color.width, color.height);
  }

  const auto t = ctx_.dispatch_sync(
      pipe_color_integrate_,
      {&buf_color_, &buf_depth_, &buf_mask_, &buf_visible_slots_,
       &buf_block_meta_, &tsdf_pool_.chunk_ptrs_buffer(), &color_pool_.chunk_ptrs_buffer(),
       &buf_frame_params_},
      nullptr,
      0u,
      last_visible_count_,
      1u,
      1u);
  return (t.gpu_ms >= 0.0) ? t.gpu_ms : t.host_ms;
}

uint32_t VulkanTsdfMapper::decay_blocks(
    const Vec3f& robot_pos_m, float decay_radius_m, uint32_t max_age_frames) {
  last_evicted_slots_.clear();
  auto* alloc_state = static_cast<AllocStateGpu*>(buf_alloc_state_.mapped);
  const uint32_t evicted_before = alloc_state->evicted_count;
  const uint32_t free_before = alloc_state->free_count;

  struct DecayPush {
    float cx, cy, cz, radius_sq;
    uint32_t hash_capacity;
    uint32_t current_frame;
    uint32_t max_age_frames;
    float block_size_m;
  } pc{
      robot_pos_m.x,
      robot_pos_m.y,
      robot_pos_m.z,
      (decay_radius_m > 0.0f) ? (decay_radius_m * decay_radius_m) : -1.0f,
      hash_capacity_,
      frame_id_,
      max_age_frames,
      block_size_from_voxel_size(config_.voxel_size_m),
  };

  ctx_.dispatch_sync(
      pipe_block_decay_,
      {&buf_hash_keys_, &buf_hash_values_, &buf_block_meta_, &buf_alloc_state_,
       &buf_free_slots_, &tsdf_pool_.chunk_ptrs_buffer(), &color_pool_.chunk_ptrs_buffer()},
      &pc,
      sizeof(pc),
      (hash_capacity_ + 255u) / 256u);

  const uint32_t evicted = alloc_state->evicted_count - evicted_before;
  if (evicted > 0u) {
    const auto* free_arr = static_cast<const uint32_t*>(buf_free_slots_.mapped);
    const uint32_t free_after = std::min(alloc_state->free_count, capacity_blocks_);
    last_evicted_slots_.reserve(evicted);
    for (uint32_t i = free_before; i < free_after; ++i) {
      const uint32_t s = free_arr[i];
      if (s < capacity_blocks_) {
        mesh_dirty_flags_[s] = 0u;
        last_evicted_slots_.push_back(s);
      }
    }
  }
  return evicted;
}

uint32_t VulkanTsdfMapper::active_block_count() const {
  const auto* keys = static_cast<const uint32_t*>(buf_hash_keys_.mapped);
  uint32_t count = 0u;
  for (uint32_t i = 0u; i < hash_capacity_; ++i) {
    if (keys[i] < kTombstoneKey) {
      ++count;
    }
  }
  return count;
}

uint32_t VulkanTsdfMapper::allocated_block_count() const {
  const auto* alloc_state = static_cast<const AllocStateGpu*>(buf_alloc_state_.mapped);
  return std::min(alloc_state->allocated_blocks, capacity_blocks_);
}

std::vector<uint32_t> VulkanTsdfMapper::collect_active_slots(
    Index3D* min_block_out, Index3D* max_block_out) const {
  const auto* keys = static_cast<const uint32_t*>(buf_hash_keys_.mapped);
  const auto* vals = static_cast<const uint32_t*>(buf_hash_values_.mapped);
  const auto* metas = static_cast<const BlockMetaGpu*>(buf_block_meta_.mapped);

  std::vector<uint32_t> slots;
  bool has_any = false;
  Index3D min_b{0, 0, 0};
  Index3D max_b{0, 0, 0};

  for (uint32_t i = 0u; i < hash_capacity_; ++i) {
    if (keys[i] >= kTombstoneKey) continue;
    const uint32_t slot = vals[i];
    if (slot >= capacity_blocks_) continue;
    slots.push_back(slot);
    const Index3D bidx{metas[slot].bx, metas[slot].by, metas[slot].bz};
    if (!has_any) {
      min_b = bidx;
      max_b = bidx;
      has_any = true;
    } else {
      min_b.x = std::min(min_b.x, bidx.x);
      min_b.y = std::min(min_b.y, bidx.y);
      min_b.z = std::min(min_b.z, bidx.z);
      max_b.x = std::max(max_b.x, bidx.x);
      max_b.y = std::max(max_b.y, bidx.y);
      max_b.z = std::max(max_b.z, bidx.z);
    }
  }

  if (min_block_out != nullptr) *min_block_out = min_b;
  if (max_block_out != nullptr) *max_block_out = max_b;
  return slots;
}

std::vector<uint32_t> VulkanTsdfMapper::consume_mesh_dirty_slots() {
  std::vector<uint32_t> dirty;
  const uint32_t limit = allocated_block_count();
  dirty.reserve(256u);
  for (uint32_t s = 0u; s < limit; ++s) {
    if (mesh_dirty_flags_[s] != 0u) {
      dirty.push_back(s);
      mesh_dirty_flags_[s] = 0u;
    }
  }
  return dirty;
}

Index3D VulkanTsdfMapper::block_index_for_slot(uint32_t slot) const {
  const auto* metas = static_cast<const BlockMetaGpu*>(buf_block_meta_.mapped);
  return Index3D{metas[slot].bx, metas[slot].by, metas[slot].bz};
}

void VulkanTsdfMapper::download_tsdf_layer(TsdfLayer& out_layer) const {
  out_layer.clear();
  const auto* keys = static_cast<const uint32_t*>(buf_hash_keys_.mapped);
  const auto* vals = static_cast<const uint32_t*>(buf_hash_values_.mapped);
  const auto* metas = static_cast<const BlockMetaGpu*>(buf_block_meta_.mapped);

  for (uint32_t i = 0u; i < hash_capacity_; ++i) {
    if (keys[i] >= kTombstoneKey) {
      continue;
    }
    const uint32_t slot = vals[i];
    if (slot >= capacity_blocks_) {
      continue;
    }
    const Index3D bidx{metas[slot].bx, metas[slot].by, metas[slot].bz};
    auto* blk = out_layer.allocate_block(bidx);
    std::memcpy(
        blk->voxels.data(),
        tsdf_pool_.slot_raw_ptr(slot),
        kVoxelsPerBlock * sizeof(TsdfVoxel));
  }
}

void VulkanTsdfMapper::download_color_layer(ColorLayer& out_layer) const {
  out_layer.clear();
  const auto* keys = static_cast<const uint32_t*>(buf_hash_keys_.mapped);
  const auto* vals = static_cast<const uint32_t*>(buf_hash_values_.mapped);
  const auto* metas = static_cast<const BlockMetaGpu*>(buf_block_meta_.mapped);

  for (uint32_t i = 0u; i < hash_capacity_; ++i) {
    if (keys[i] >= kTombstoneKey) {
      continue;
    }
    const uint32_t slot = vals[i];
    if (slot >= capacity_blocks_) {
      continue;
    }
    const Index3D bidx{metas[slot].bx, metas[slot].by, metas[slot].bz};
    auto* blk = out_layer.allocate_block(bidx);
    std::memcpy(
        blk->voxels.data(),
        color_pool_.slot_raw_ptr(slot),
        kVoxelsPerBlock * sizeof(ColorVoxel));
  }
}

}  // namespace qublox::gpu
