// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 void (voidrobot)

#pragma once

#include <vulkan/vulkan.h>

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <mutex>
#include <string>
#include <vector>

namespace vkblox::vk {

struct MemoryHeapInfo {
  uint32_t index = 0;
  uint64_t size_bytes = 0;
  VkMemoryHeapFlags flags = 0;
};

struct MemoryTypeInfo {
  uint32_t index = 0;
  uint32_t heap_index = 0;
  VkMemoryPropertyFlags property_flags = 0;
};

struct VulkanDeviceInfo {
  uint32_t index = 0;
  std::string device_name;
  uint32_t vendor_id = 0;
  uint32_t device_id = 0;
  VkPhysicalDeviceType device_type = VK_PHYSICAL_DEVICE_TYPE_OTHER;

  uint32_t api_major = 0;
  uint32_t api_minor = 0;
  uint32_t api_patch = 0;
  uint32_t driver_version = 0;
  std::string driver_name;
  std::string driver_info;

  uint32_t compute_queue_family = UINT32_MAX;
  uint32_t compute_queue_count = 0;
  uint32_t timestamp_valid_bits = 0;
  float timestamp_period_ns = 0.0f;

  // Compute limits
  uint32_t max_compute_shared_memory_size = 0;
  uint32_t max_compute_work_group_invocations = 0;
  uint32_t max_compute_work_group_size[3] = {0, 0, 0};
  uint32_t max_compute_work_group_count[3] = {0, 0, 0};
  uint32_t max_storage_buffer_range = 0;

  // Subgroup properties
  uint32_t subgroup_size = 0;
  VkShaderStageFlags subgroup_supported_stages = 0;
  VkSubgroupFeatureFlags subgroup_supported_operations = 0;
  bool subgroup_quad_all_stages = false;

  // Memory layout
  std::vector<MemoryHeapInfo> memory_heaps;
  std::vector<MemoryTypeInfo> memory_types;
  bool has_uma_host_visible_device_local = false;
  uint64_t uma_heap_size_bytes = 0;

  // Key extensions for vkblox
  bool ext_external_memory_dma_buf = false;
  bool ext_shader_atomic_float = false;
  bool khr_buffer_device_address = false;
  bool khr_shader_float16_int8 = false;
  bool khr_16bit_storage = false;
  bool khr_8bit_storage = false;
  bool khr_timeline_semaphore = false;
  bool ext_memory_budget = false;

  // Feature flags (Vulkan 1.2)
  bool feature_shader_float16 = false;
  bool feature_shader_int8 = false;
  bool feature_buffer_device_address = false;
  bool feature_timeline_semaphore = false;
};

struct ContextOptions {
  int32_t device_index = -1;  // -1: auto-select GPU, fallback to CPU
  bool enable_validation = true;
};

struct Buffer {
  VkBuffer handle = VK_NULL_HANDLE;
  VkDeviceMemory memory = VK_NULL_HANDLE;
  VkDeviceSize size = 0;
  VkMemoryPropertyFlags memory_properties = 0;
  void* mapped = nullptr;
  uint64_t device_address = 0;
};

struct ComputePipeline {
  VkShaderModule shader_module = VK_NULL_HANDLE;
  VkDescriptorSetLayout descriptor_set_layout = VK_NULL_HANDLE;
  VkPipelineLayout pipeline_layout = VK_NULL_HANDLE;
  VkPipeline pipeline = VK_NULL_HANDLE;
  uint32_t binding_count = 0;
  uint32_t push_constant_size = 0;
};

struct DispatchTiming {
  double host_ms = 0.0;
  double gpu_ms = -1.0;  // Negative when GPU timestamps are unavailable.
};

std::string device_type_to_string(VkPhysicalDeviceType type);
std::filesystem::path resolve_shader_path(const std::string& relative_path);

class VulkanContext {
 public:
  explicit VulkanContext(const ContextOptions& options = {});
  ~VulkanContext();

  VulkanContext(const VulkanContext&) = delete;
  VulkanContext& operator=(const VulkanContext&) = delete;

  const std::vector<VulkanDeviceInfo>& all_devices() const { return all_devices_; }
  const VulkanDeviceInfo& device_info() const { return active_device_info_; }
  bool validation_enabled() const { return validation_enabled_; }
  bool dmabuf_import_enabled() const { return dmabuf_import_enabled_; }
  bool buffer_device_address_enabled() const { return bda_enabled_; }

  VkDevice device() const { return device_; }
  VkQueue compute_queue() const { return compute_queue_; }

  // Allocate storage buffer. Prefers DEVICE_LOCAL | HOST_VISIBLE | HOST_COHERENT (UMA)
  // when prefer_uma is true, falling back to HOST_VISIBLE | HOST_COHERENT.
  // When enable_bda is true, allocates with VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT
  // and populates Buffer::device_address via vkGetBufferDeviceAddress.
  Buffer create_storage_buffer(VkDeviceSize size, bool prefer_uma = true,
                               bool enable_bda = false) const;
  // Zero-copy import of an external Linux DMA-BUF file descriptor as a storage buffer.
  // On success, Vulkan takes ownership of dmabuf_fd per VK_KHR_external_memory_fd spec.
  Buffer import_dmabuf_storage_buffer(int dmabuf_fd, VkDeviceSize size) const;
  void destroy_buffer(Buffer& buffer) const;

  ComputePipeline create_compute_pipeline(const std::filesystem::path& spv_path,
                                          uint32_t storage_buffer_binding_count,
                                          uint32_t push_constant_size) const;
  void destroy_compute_pipeline(ComputePipeline& pipeline) const;

  DispatchTiming dispatch_sync(const ComputePipeline& pipeline,
                               const std::vector<const Buffer*>& buffers,
                               const void* push_constants, uint32_t push_constant_size,
                               uint32_t group_count_x, uint32_t group_count_y = 1,
                               uint32_t group_count_z = 1) const;

  // Batches multiple compute dispatches into a single command buffer + single vkQueueSubmit
  // with COMPUTE->COMPUTE memory barriers between steps (eliminates per-dispatch fence overhead).
  struct BatchDispatchItem {
    const ComputePipeline* pipeline = nullptr;
    std::vector<const Buffer*> buffers;
    std::vector<uint8_t> push_constants;
    uint32_t group_count_x = 1;
    uint32_t group_count_y = 1;
    uint32_t group_count_z = 1;
  };

  DispatchTiming dispatch_batch_sync(const std::vector<BatchDispatchItem>& items) const;

 private:
  uint32_t find_memory_type(uint32_t type_filter, VkMemoryPropertyFlags required) const;

  VkInstance instance_ = VK_NULL_HANDLE;
  VkPhysicalDevice physical_device_ = VK_NULL_HANDLE;
  VkDevice device_ = VK_NULL_HANDLE;
  VkQueue compute_queue_ = VK_NULL_HANDLE;
  VkCommandPool command_pool_ = VK_NULL_HANDLE;
  VkDescriptorPool descriptor_pool_ = VK_NULL_HANDLE;
  VkQueryPool timestamp_query_pool_ = VK_NULL_HANDLE;
  VkFence fence_ = VK_NULL_HANDLE;

  bool validation_enabled_ = false;
  bool dmabuf_import_enabled_ = false;
  bool bda_enabled_ = false;
  std::vector<VulkanDeviceInfo> all_devices_;
  VulkanDeviceInfo active_device_info_;
  mutable std::mutex dispatch_mutex_;
};

}  // namespace vkblox::vk
