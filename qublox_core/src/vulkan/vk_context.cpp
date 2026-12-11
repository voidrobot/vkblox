#include "qublox/vulkan/vk_context.hpp"

#include <algorithm>
#include <chrono>
#include <cstring>
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <unordered_set>

namespace qublox::vk {

namespace {

void check_vk(VkResult result, const char* what) {
  if (result != VK_SUCCESS) {
    std::ostringstream oss;
    oss << "Vulkan error (" << static_cast<int>(result) << ") at " << what;
    throw std::runtime_error(oss.str());
  }
}

bool has_validation_layer() {
  uint32_t count = 0;
  if (vkEnumerateInstanceLayerProperties(&count, nullptr) != VK_SUCCESS || count == 0) {
    return false;
  }
  std::vector<VkLayerProperties> layers(count);
  if (vkEnumerateInstanceLayerProperties(&count, layers.data()) != VK_SUCCESS) {
    return false;
  }
  for (const auto& layer : layers) {
    if (std::strcmp(layer.layerName, "VK_LAYER_KHRONOS_validation") == 0) {
      return true;
    }
  }
  return false;
}

VulkanDeviceInfo inspect_physical_device(VkPhysicalDevice phys, uint32_t index) {
  VulkanDeviceInfo info{};
  info.index = index;

  VkPhysicalDeviceProperties base_props{};
  vkGetPhysicalDeviceProperties(phys, &base_props);

  info.device_name = base_props.deviceName;
  info.vendor_id = base_props.vendorID;
  info.device_id = base_props.deviceID;
  info.device_type = base_props.deviceType;
  info.api_major = VK_VERSION_MAJOR(base_props.apiVersion);
  info.api_minor = VK_VERSION_MINOR(base_props.apiVersion);
  info.api_patch = VK_VERSION_PATCH(base_props.apiVersion);
  info.driver_version = base_props.driverVersion;
  info.timestamp_period_ns = base_props.limits.timestampPeriod;

  info.max_compute_shared_memory_size = base_props.limits.maxComputeSharedMemorySize;
  info.max_compute_work_group_invocations = base_props.limits.maxComputeWorkGroupInvocations;
  for (int i = 0; i < 3; ++i) {
    info.max_compute_work_group_size[i] = base_props.limits.maxComputeWorkGroupSize[i];
    info.max_compute_work_group_count[i] = base_props.limits.maxComputeWorkGroupCount[i];
  }
  info.max_storage_buffer_range = base_props.limits.maxStorageBufferRange;

  // Query Vulkan 1.1/1.2 extended properties (Subgroup + DriverProperties)
  if (base_props.apiVersion >= VK_API_VERSION_1_1) {
    VkPhysicalDeviceDriverProperties driver_props{};
    driver_props.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DRIVER_PROPERTIES;

    VkPhysicalDeviceSubgroupProperties subgroup_props{};
    subgroup_props.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_PROPERTIES;
    subgroup_props.pNext = (base_props.apiVersion >= VK_API_VERSION_1_2) ? &driver_props : nullptr;

    VkPhysicalDeviceProperties2 props2{};
    props2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2;
    props2.pNext = &subgroup_props;
    vkGetPhysicalDeviceProperties2(phys, &props2);

    info.subgroup_size = subgroup_props.subgroupSize;
    info.subgroup_supported_stages = subgroup_props.supportedStages;
    info.subgroup_supported_operations = subgroup_props.supportedOperations;
    info.subgroup_quad_all_stages = (subgroup_props.quadOperationsInAllStages == VK_TRUE);

    if (base_props.apiVersion >= VK_API_VERSION_1_2) {
      info.driver_name = driver_props.driverName;
      info.driver_info = driver_props.driverInfo;
    }
  }

  // Queue families
  uint32_t qf_count = 0;
  vkGetPhysicalDeviceQueueFamilyProperties(phys, &qf_count, nullptr);
  std::vector<VkQueueFamilyProperties> qfs(qf_count);
  vkGetPhysicalDeviceQueueFamilyProperties(phys, &qf_count, qfs.data());

  // Prefer dedicated compute queue if available, otherwise any compute-capable queue.
  for (uint32_t i = 0; i < qf_count; ++i) {
    const bool has_compute = (qfs[i].queueFlags & VK_QUEUE_COMPUTE_BIT) != 0;
    const bool has_graphics = (qfs[i].queueFlags & VK_QUEUE_GRAPHICS_BIT) != 0;
    if (has_compute && !has_graphics) {
      info.compute_queue_family = i;
      info.compute_queue_count = qfs[i].queueCount;
      info.timestamp_valid_bits = qfs[i].timestampValidBits;
      break;
    }
  }
  if (info.compute_queue_family == UINT32_MAX) {
    for (uint32_t i = 0; i < qf_count; ++i) {
      if ((qfs[i].queueFlags & VK_QUEUE_COMPUTE_BIT) != 0) {
        info.compute_queue_family = i;
        info.compute_queue_count = qfs[i].queueCount;
        info.timestamp_valid_bits = qfs[i].timestampValidBits;
        break;
      }
    }
  }

  // Memory properties
  VkPhysicalDeviceMemoryProperties mem_props{};
  vkGetPhysicalDeviceMemoryProperties(phys, &mem_props);
  for (uint32_t i = 0; i < mem_props.memoryHeapCount; ++i) {
    info.memory_heaps.push_back(MemoryHeapInfo{
        i,
        static_cast<uint64_t>(mem_props.memoryHeaps[i].size),
        mem_props.memoryHeaps[i].flags,
    });
  }
  for (uint32_t i = 0; i < mem_props.memoryTypeCount; ++i) {
    const auto& mt = mem_props.memoryTypes[i];
    info.memory_types.push_back(MemoryTypeInfo{i, mt.heapIndex, mt.propertyFlags});
    const VkMemoryPropertyFlags uma_mask =
        VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT | VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT;
    if ((mt.propertyFlags & uma_mask) == uma_mask) {
      info.has_uma_host_visible_device_local = true;
      info.uma_heap_size_bytes = std::max(
          info.uma_heap_size_bytes,
          static_cast<uint64_t>(mem_props.memoryHeaps[mt.heapIndex].size));
    }
  }

  // Extensions
  uint32_t ext_count = 0;
  vkEnumerateDeviceExtensionProperties(phys, nullptr, &ext_count, nullptr);
  std::vector<VkExtensionProperties> exts(ext_count);
  vkEnumerateDeviceExtensionProperties(phys, nullptr, &ext_count, exts.data());
  std::unordered_set<std::string> ext_set;
  ext_set.reserve(ext_count);
  for (const auto& e : exts) {
    ext_set.emplace(e.extensionName);
  }

  info.ext_external_memory_dma_buf = ext_set.count("VK_EXT_external_memory_dma_buf") > 0;
  info.ext_shader_atomic_float = ext_set.count("VK_EXT_shader_atomic_float") > 0;
  info.khr_buffer_device_address = ext_set.count("VK_KHR_buffer_device_address") > 0;
  info.khr_shader_float16_int8 = ext_set.count("VK_KHR_shader_float16_int8") > 0;
  info.khr_16bit_storage = ext_set.count("VK_KHR_16bit_storage") > 0;
  info.khr_8bit_storage = ext_set.count("VK_KHR_8bit_storage") > 0;
  info.khr_timeline_semaphore = ext_set.count("VK_KHR_timeline_semaphore") > 0;
  info.ext_memory_budget = ext_set.count("VK_EXT_memory_budget") > 0;

  // Vulkan 1.2 feature query
  if (base_props.apiVersion >= VK_API_VERSION_1_2) {
    VkPhysicalDeviceVulkan12Features vk12_features{};
    vk12_features.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES;
    VkPhysicalDeviceFeatures2 features2{};
    features2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
    features2.pNext = &vk12_features;
    vkGetPhysicalDeviceFeatures2(phys, &features2);

    info.feature_shader_float16 = (vk12_features.shaderFloat16 == VK_TRUE);
    info.feature_shader_int8 = (vk12_features.shaderInt8 == VK_TRUE);
    info.feature_buffer_device_address = (vk12_features.bufferDeviceAddress == VK_TRUE);
    info.feature_timeline_semaphore = (vk12_features.timelineSemaphore == VK_TRUE);
  }

  return info;
}

std::vector<uint32_t> read_spv_file(const std::filesystem::path& path) {
  std::ifstream file(path, std::ios::ate | std::ios::binary);
  if (!file.is_open()) {
    throw std::runtime_error("Failed to open SPIR-V file: " + path.string());
  }
  const std::streamsize byte_size = file.tellg();
  if (byte_size <= 0 || (byte_size % 4) != 0) {
    throw std::runtime_error("Invalid SPIR-V file size: " + path.string());
  }
  std::vector<uint32_t> code(static_cast<size_t>(byte_size) / 4);
  file.seekg(0);
  file.read(reinterpret_cast<char*>(code.data()), byte_size);
  if (!file) {
    throw std::runtime_error("Failed to read SPIR-V file: " + path.string());
  }
  return code;
}

int device_priority(VkPhysicalDeviceType type) {
  switch (type) {
    case VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU:
      return 3;
    case VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU:
      return 2;
    case VK_PHYSICAL_DEVICE_TYPE_VIRTUAL_GPU:
      return 1;
    case VK_PHYSICAL_DEVICE_TYPE_CPU:
      return 0;
    default:
      return -1;
  }
}

}  // namespace

std::string device_type_to_string(VkPhysicalDeviceType type) {
  switch (type) {
    case VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU:
      return "INTEGRATED_GPU";
    case VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU:
      return "DISCRETE_GPU";
    case VK_PHYSICAL_DEVICE_TYPE_VIRTUAL_GPU:
      return "VIRTUAL_GPU";
    case VK_PHYSICAL_DEVICE_TYPE_CPU:
      return "CPU";
    default:
      return "OTHER";
  }
}

std::filesystem::path resolve_shader_path(const std::string& relative_path) {
  std::filesystem::path build_candidate = std::filesystem::path(QUBLOX_BUILD_SHADER_DIR) / relative_path;
  if (std::filesystem::exists(build_candidate)) {
    return build_candidate;
  }
  std::filesystem::path install_candidate = std::filesystem::path(QUBLOX_INSTALL_SHADER_DIR) / relative_path;
  if (std::filesystem::exists(install_candidate)) {
    return install_candidate;
  }
  throw std::runtime_error("Shader not found: " + relative_path);
}

VulkanContext::VulkanContext(const ContextOptions& options) {
  VkApplicationInfo app_info{};
  app_info.sType = VK_STRUCTURE_TYPE_APPLICATION_INFO;
  app_info.pApplicationName = "qublox_core";
  app_info.applicationVersion = VK_MAKE_VERSION(0, 1, 0);
  app_info.pEngineName = "qublox";
  app_info.engineVersion = VK_MAKE_VERSION(0, 1, 0);
  app_info.apiVersion = VK_API_VERSION_1_2;

  std::vector<const char*> layers;
  if (options.enable_validation && has_validation_layer()) {
    layers.push_back("VK_LAYER_KHRONOS_validation");
    validation_enabled_ = true;
  }

  VkInstanceCreateInfo inst_info{};
  inst_info.sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO;
  inst_info.pApplicationInfo = &app_info;
  inst_info.enabledLayerCount = static_cast<uint32_t>(layers.size());
  inst_info.ppEnabledLayerNames = layers.empty() ? nullptr : layers.data();

  check_vk(vkCreateInstance(&inst_info, nullptr, &instance_), "vkCreateInstance");

  uint32_t device_count = 0;
  check_vk(vkEnumeratePhysicalDevices(instance_, &device_count, nullptr),
           "vkEnumeratePhysicalDevices(count)");
  if (device_count == 0) {
    vkDestroyInstance(instance_, nullptr);
    instance_ = VK_NULL_HANDLE;
    throw std::runtime_error("No Vulkan physical devices found.");
  }

  std::vector<VkPhysicalDevice> phys_devices(device_count);
  check_vk(vkEnumeratePhysicalDevices(instance_, &device_count, phys_devices.data()),
           "vkEnumeratePhysicalDevices(list)");

  all_devices_.reserve(device_count);
  for (uint32_t i = 0; i < device_count; ++i) {
    all_devices_.push_back(inspect_physical_device(phys_devices[i], i));
  }

  uint32_t chosen = UINT32_MAX;
  if (options.device_index >= 0) {
    if (static_cast<uint32_t>(options.device_index) >= device_count) {
      vkDestroyInstance(instance_, nullptr);
      instance_ = VK_NULL_HANDLE;
      throw std::runtime_error("Requested Vulkan device index out of range.");
    }
    chosen = static_cast<uint32_t>(options.device_index);
  } else {
    int best_score = -100;
    for (uint32_t i = 0; i < device_count; ++i) {
      if (all_devices_[i].compute_queue_family == UINT32_MAX) {
        continue;
      }
      int score = device_priority(all_devices_[i].device_type);
      if (score > best_score) {
        best_score = score;
        chosen = i;
      }
    }
  }

  if (chosen == UINT32_MAX || all_devices_[chosen].compute_queue_family == UINT32_MAX) {
    vkDestroyInstance(instance_, nullptr);
    instance_ = VK_NULL_HANDLE;
    throw std::runtime_error("No compute-capable Vulkan device available.");
  }

  physical_device_ = phys_devices[chosen];
  active_device_info_ = all_devices_[chosen];

  float queue_priority = 1.0f;
  VkDeviceQueueCreateInfo queue_info{};
  queue_info.sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO;
  queue_info.queueFamilyIndex = active_device_info_.compute_queue_family;
  queue_info.queueCount = 1;
  queue_info.pQueuePriorities = &queue_priority;

  std::vector<const char*> device_extensions;
  if (active_device_info_.ext_external_memory_dma_buf) {
    device_extensions.push_back(VK_KHR_EXTERNAL_MEMORY_EXTENSION_NAME);
    device_extensions.push_back(VK_KHR_EXTERNAL_MEMORY_FD_EXTENSION_NAME);
    device_extensions.push_back(VK_EXT_EXTERNAL_MEMORY_DMA_BUF_EXTENSION_NAME);
    dmabuf_import_enabled_ = true;
  }

  VkDeviceCreateInfo dev_info{};
  dev_info.sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO;
  dev_info.queueCreateInfoCount = 1;
  dev_info.pQueueCreateInfos = &queue_info;
  dev_info.enabledExtensionCount = static_cast<uint32_t>(device_extensions.size());
  dev_info.ppEnabledExtensionNames = device_extensions.empty() ? nullptr : device_extensions.data();

  check_vk(vkCreateDevice(physical_device_, &dev_info, nullptr, &device_), "vkCreateDevice");
  vkGetDeviceQueue(device_, active_device_info_.compute_queue_family, 0, &compute_queue_);

  VkCommandPoolCreateInfo pool_info{};
  pool_info.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
  pool_info.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
  pool_info.queueFamilyIndex = active_device_info_.compute_queue_family;
  check_vk(vkCreateCommandPool(device_, &pool_info, nullptr, &command_pool_),
           "vkCreateCommandPool");

  VkDescriptorPoolSize desc_pool_size{};
  desc_pool_size.type = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
  desc_pool_size.descriptorCount = 512;

  VkDescriptorPoolCreateInfo desc_pool_info{};
  desc_pool_info.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
  desc_pool_info.flags = VK_DESCRIPTOR_POOL_CREATE_FREE_DESCRIPTOR_SET_BIT;
  desc_pool_info.maxSets = 128;
  desc_pool_info.poolSizeCount = 1;
  desc_pool_info.pPoolSizes = &desc_pool_size;
  check_vk(vkCreateDescriptorPool(device_, &desc_pool_info, nullptr, &descriptor_pool_),
           "vkCreateDescriptorPool");

  if (active_device_info_.timestamp_valid_bits > 0 &&
      active_device_info_.timestamp_period_ns > 0.0f) {
    VkQueryPoolCreateInfo qp_info{};
    qp_info.sType = VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO;
    qp_info.queryType = VK_QUERY_TYPE_TIMESTAMP;
    qp_info.queryCount = 2;
    if (vkCreateQueryPool(device_, &qp_info, nullptr, &timestamp_query_pool_) != VK_SUCCESS) {
      timestamp_query_pool_ = VK_NULL_HANDLE;
    }
  }

  VkFenceCreateInfo fence_info{};
  fence_info.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO;
  check_vk(vkCreateFence(device_, &fence_info, nullptr, &fence_), "vkCreateFence");
}

VulkanContext::~VulkanContext() {
  if (device_ != VK_NULL_HANDLE) {
    vkDeviceWaitIdle(device_);
    if (fence_ != VK_NULL_HANDLE) {
      vkDestroyFence(device_, fence_, nullptr);
    }
    if (timestamp_query_pool_ != VK_NULL_HANDLE) {
      vkDestroyQueryPool(device_, timestamp_query_pool_, nullptr);
    }
    if (descriptor_pool_ != VK_NULL_HANDLE) {
      vkDestroyDescriptorPool(device_, descriptor_pool_, nullptr);
    }
    if (command_pool_ != VK_NULL_HANDLE) {
      vkDestroyCommandPool(device_, command_pool_, nullptr);
    }
    vkDestroyDevice(device_, nullptr);
  }
  if (instance_ != VK_NULL_HANDLE) {
    vkDestroyInstance(instance_, nullptr);
  }
}

uint32_t VulkanContext::find_memory_type(
    uint32_t type_filter, VkMemoryPropertyFlags required) const {
  VkPhysicalDeviceMemoryProperties mem_props{};
  vkGetPhysicalDeviceMemoryProperties(physical_device_, &mem_props);
  for (uint32_t i = 0; i < mem_props.memoryTypeCount; ++i) {
    if ((type_filter & (1u << i)) != 0 &&
        (mem_props.memoryTypes[i].propertyFlags & required) == required) {
      return i;
    }
  }
  return UINT32_MAX;
}

Buffer VulkanContext::create_storage_buffer(VkDeviceSize size, bool prefer_uma) const {
  Buffer buf{};
  buf.size = size;

  VkBufferCreateInfo buf_info{};
  buf_info.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
  buf_info.size = size;
  buf_info.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT |
                   VK_BUFFER_USAGE_TRANSFER_SRC_BIT |
                   VK_BUFFER_USAGE_TRANSFER_DST_BIT;
  buf_info.sharingMode = VK_SHARING_MODE_EXCLUSIVE;

  check_vk(vkCreateBuffer(device_, &buf_info, nullptr, &buf.handle), "vkCreateBuffer");

  VkMemoryRequirements mem_req{};
  vkGetBufferMemoryRequirements(device_, buf.handle, &mem_req);

  uint32_t mem_type_idx = UINT32_MAX;
  VkMemoryPropertyFlags chosen_flags = 0;

  if (prefer_uma) {
    const VkMemoryPropertyFlags uma_flags =
        VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT |
        VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
        VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
    mem_type_idx = find_memory_type(mem_req.memoryTypeBits, uma_flags);
    if (mem_type_idx != UINT32_MAX) {
      chosen_flags = uma_flags;
    }
  }

  if (mem_type_idx == UINT32_MAX) {
    const VkMemoryPropertyFlags host_flags =
        VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
    mem_type_idx = find_memory_type(mem_req.memoryTypeBits, host_flags);
    chosen_flags = host_flags;
  }

  if (mem_type_idx == UINT32_MAX) {
    vkDestroyBuffer(device_, buf.handle, nullptr);
    throw std::runtime_error("No suitable Vulkan memory type found for storage buffer.");
  }

  VkMemoryAllocateInfo alloc_info{};
  alloc_info.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
  alloc_info.allocationSize = mem_req.size;
  alloc_info.memoryTypeIndex = mem_type_idx;

  check_vk(vkAllocateMemory(device_, &alloc_info, nullptr, &buf.memory), "vkAllocateMemory");
  check_vk(vkBindBufferMemory(device_, buf.handle, buf.memory, 0), "vkBindBufferMemory");
  check_vk(vkMapMemory(device_, buf.memory, 0, size, 0, &buf.mapped), "vkMapMemory");
  buf.memory_properties = chosen_flags;

  return buf;
}

Buffer VulkanContext::import_dmabuf_storage_buffer(int dmabuf_fd, VkDeviceSize size) const {
  if (!dmabuf_import_enabled_) {
    throw std::runtime_error("VK_EXT_external_memory_dma_buf is not enabled on this device.");
  }
  if (dmabuf_fd < 0 || size == 0) {
    throw std::invalid_argument("Invalid dmabuf_fd or size for DMA-BUF import.");
  }

  auto get_mem_fd_props = reinterpret_cast<PFN_vkGetMemoryFdPropertiesKHR>(
      vkGetDeviceProcAddr(device_, "vkGetMemoryFdPropertiesKHR"));
  if (get_mem_fd_props == nullptr) {
    throw std::runtime_error("vkGetMemoryFdPropertiesKHR function pointer not available.");
  }

  VkExternalMemoryBufferCreateInfo ext_buf_info{};
  ext_buf_info.sType = VK_STRUCTURE_TYPE_EXTERNAL_MEMORY_BUFFER_CREATE_INFO;
  ext_buf_info.handleTypes = VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT;

  VkBufferCreateInfo buf_info{};
  buf_info.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
  buf_info.pNext = &ext_buf_info;
  buf_info.size = size;
  buf_info.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT;
  buf_info.sharingMode = VK_SHARING_MODE_EXCLUSIVE;

  Buffer buf{};
  buf.size = size;
  check_vk(vkCreateBuffer(device_, &buf_info, nullptr, &buf.handle), "vkCreateBuffer(dmabuf)");

  VkMemoryRequirements mem_req{};
  vkGetBufferMemoryRequirements(device_, buf.handle, &mem_req);

  VkMemoryFdPropertiesKHR fd_props{};
  fd_props.sType = VK_STRUCTURE_TYPE_MEMORY_FD_PROPERTIES_KHR;
  VkResult fd_res = get_mem_fd_props(
      device_, VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT, dmabuf_fd, &fd_props);
  if (fd_res != VK_SUCCESS) {
    vkDestroyBuffer(device_, buf.handle, nullptr);
    check_vk(fd_res, "vkGetMemoryFdPropertiesKHR");
  }

  const uint32_t combined_mask = mem_req.memoryTypeBits & fd_props.memoryTypeBits;
  uint32_t mem_type_idx = find_memory_type(combined_mask, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
  if (mem_type_idx == UINT32_MAX) {
    mem_type_idx = find_memory_type(combined_mask, 0);
  }
  if (mem_type_idx == UINT32_MAX) {
    vkDestroyBuffer(device_, buf.handle, nullptr);
    throw std::runtime_error("No compatible Vulkan memory type for DMA-BUF FD.");
  }

  VkImportMemoryFdInfoKHR import_info{};
  import_info.sType = VK_STRUCTURE_TYPE_IMPORT_MEMORY_FD_INFO_KHR;
  import_info.handleType = VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT;
  import_info.fd = dmabuf_fd;

  VkMemoryAllocateInfo alloc_info{};
  alloc_info.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
  alloc_info.pNext = &import_info;
  alloc_info.allocationSize = std::max(mem_req.size, size);
  alloc_info.memoryTypeIndex = mem_type_idx;

  VkResult alloc_res = vkAllocateMemory(device_, &alloc_info, nullptr, &buf.memory);
  if (alloc_res != VK_SUCCESS) {
    vkDestroyBuffer(device_, buf.handle, nullptr);
    check_vk(alloc_res, "vkAllocateMemory(dmabuf)");
  }

  check_vk(vkBindBufferMemory(device_, buf.handle, buf.memory, 0), "vkBindBufferMemory(dmabuf)");
  return buf;
}

void VulkanContext::destroy_buffer(Buffer& buffer) const {
  if (buffer.mapped != nullptr && buffer.memory != VK_NULL_HANDLE) {
    vkUnmapMemory(device_, buffer.memory);
    buffer.mapped = nullptr;
  }
  if (buffer.handle != VK_NULL_HANDLE) {
    vkDestroyBuffer(device_, buffer.handle, nullptr);
    buffer.handle = VK_NULL_HANDLE;
  }
  if (buffer.memory != VK_NULL_HANDLE) {
    vkFreeMemory(device_, buffer.memory, nullptr);
    buffer.memory = VK_NULL_HANDLE;
  }
  buffer.size = 0;
}

ComputePipeline VulkanContext::create_compute_pipeline(
    const std::filesystem::path& spv_path,
    uint32_t storage_buffer_binding_count,
    uint32_t push_constant_size) const {
  ComputePipeline pipe{};
  pipe.binding_count = storage_buffer_binding_count;
  pipe.push_constant_size = push_constant_size;

  const auto spirv = read_spv_file(spv_path);

  VkShaderModuleCreateInfo sm_info{};
  sm_info.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
  sm_info.codeSize = spirv.size() * sizeof(uint32_t);
  sm_info.pCode = spirv.data();
  check_vk(vkCreateShaderModule(device_, &sm_info, nullptr, &pipe.shader_module),
           "vkCreateShaderModule");

  std::vector<VkDescriptorSetLayoutBinding> bindings(storage_buffer_binding_count);
  for (uint32_t i = 0; i < storage_buffer_binding_count; ++i) {
    bindings[i].binding = i;
    bindings[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    bindings[i].descriptorCount = 1;
    bindings[i].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
  }

  VkDescriptorSetLayoutCreateInfo dsl_info{};
  dsl_info.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
  dsl_info.bindingCount = storage_buffer_binding_count;
  dsl_info.pBindings = bindings.data();
  check_vk(vkCreateDescriptorSetLayout(device_, &dsl_info, nullptr, &pipe.descriptor_set_layout),
           "vkCreateDescriptorSetLayout");

  VkPushConstantRange pc_range{};
  pc_range.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
  pc_range.offset = 0;
  pc_range.size = push_constant_size;

  VkPipelineLayoutCreateInfo pl_info{};
  pl_info.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
  pl_info.setLayoutCount = 1;
  pl_info.pSetLayouts = &pipe.descriptor_set_layout;
  pl_info.pushConstantRangeCount = (push_constant_size > 0) ? 1u : 0u;
  pl_info.pPushConstantRanges = (push_constant_size > 0) ? &pc_range : nullptr;
  check_vk(vkCreatePipelineLayout(device_, &pl_info, nullptr, &pipe.pipeline_layout),
           "vkCreatePipelineLayout");

  VkPipelineShaderStageCreateInfo stage_info{};
  stage_info.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
  stage_info.stage = VK_SHADER_STAGE_COMPUTE_BIT;
  stage_info.module = pipe.shader_module;
  stage_info.pName = "main";

  VkComputePipelineCreateInfo cp_info{};
  cp_info.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
  cp_info.stage = stage_info;
  cp_info.layout = pipe.pipeline_layout;
  check_vk(vkCreateComputePipelines(device_, VK_NULL_HANDLE, 1, &cp_info, nullptr, &pipe.pipeline),
           "vkCreateComputePipelines");

  return pipe;
}

void VulkanContext::destroy_compute_pipeline(ComputePipeline& pipeline) const {
  if (pipeline.pipeline != VK_NULL_HANDLE) {
    vkDestroyPipeline(device_, pipeline.pipeline, nullptr);
    pipeline.pipeline = VK_NULL_HANDLE;
  }
  if (pipeline.pipeline_layout != VK_NULL_HANDLE) {
    vkDestroyPipelineLayout(device_, pipeline.pipeline_layout, nullptr);
    pipeline.pipeline_layout = VK_NULL_HANDLE;
  }
  if (pipeline.descriptor_set_layout != VK_NULL_HANDLE) {
    vkDestroyDescriptorSetLayout(device_, pipeline.descriptor_set_layout, nullptr);
    pipeline.descriptor_set_layout = VK_NULL_HANDLE;
  }
  if (pipeline.shader_module != VK_NULL_HANDLE) {
    vkDestroyShaderModule(device_, pipeline.shader_module, nullptr);
    pipeline.shader_module = VK_NULL_HANDLE;
  }
}

DispatchTiming VulkanContext::dispatch_sync(
    const ComputePipeline& pipeline,
    const std::vector<const Buffer*>& buffers,
    const void* push_constants,
    uint32_t push_constant_size,
    uint32_t group_count_x,
    uint32_t group_count_y,
    uint32_t group_count_z) const {
  if (buffers.size() != pipeline.binding_count) {
    throw std::runtime_error("Buffer count does not match pipeline binding count.");
  }

  VkDescriptorSetAllocateInfo ds_alloc{};
  ds_alloc.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
  ds_alloc.descriptorPool = descriptor_pool_;
  ds_alloc.descriptorSetCount = 1;
  ds_alloc.pSetLayouts = &pipeline.descriptor_set_layout;

  VkDescriptorSet desc_set = VK_NULL_HANDLE;
  check_vk(vkAllocateDescriptorSets(device_, &ds_alloc, &desc_set), "vkAllocateDescriptorSets");

  std::vector<VkDescriptorBufferInfo> buf_infos(buffers.size());
  std::vector<VkWriteDescriptorSet> writes(buffers.size());
  for (size_t i = 0; i < buffers.size(); ++i) {
    buf_infos[i].buffer = buffers[i]->handle;
    buf_infos[i].offset = 0;
    buf_infos[i].range = buffers[i]->size;

    writes[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
    writes[i].dstSet = desc_set;
    writes[i].dstBinding = static_cast<uint32_t>(i);
    writes[i].descriptorCount = 1;
    writes[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    writes[i].pBufferInfo = &buf_infos[i];
  }
  vkUpdateDescriptorSets(device_, static_cast<uint32_t>(writes.size()), writes.data(), 0, nullptr);

  VkCommandBufferAllocateInfo cb_alloc{};
  cb_alloc.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
  cb_alloc.commandPool = command_pool_;
  cb_alloc.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
  cb_alloc.commandBufferCount = 1;

  VkCommandBuffer cmd = VK_NULL_HANDLE;
  check_vk(vkAllocateCommandBuffers(device_, &cb_alloc, &cmd), "vkAllocateCommandBuffers");

  VkCommandBufferBeginInfo begin_info{};
  begin_info.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
  begin_info.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
  check_vk(vkBeginCommandBuffer(cmd, &begin_info), "vkBeginCommandBuffer");

  if (timestamp_query_pool_ != VK_NULL_HANDLE) {
    vkCmdResetQueryPool(cmd, timestamp_query_pool_, 0, 2);
    vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, timestamp_query_pool_, 0);
  }

  vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline.pipeline);
  vkCmdBindDescriptorSets(
      cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline.pipeline_layout, 0, 1, &desc_set, 0, nullptr);
  if (push_constants != nullptr && push_constant_size > 0) {
    vkCmdPushConstants(
        cmd, pipeline.pipeline_layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, push_constant_size,
        push_constants);
  }
  vkCmdDispatch(cmd, group_count_x, group_count_y, group_count_z);

  VkMemoryBarrier barrier{};
  barrier.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
  barrier.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
  barrier.dstAccessMask = VK_ACCESS_HOST_READ_BIT | VK_ACCESS_SHADER_READ_BIT;
  vkCmdPipelineBarrier(
      cmd,
      VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
      VK_PIPELINE_STAGE_HOST_BIT | VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
      0,
      1, &barrier,
      0, nullptr,
      0, nullptr);

  if (timestamp_query_pool_ != VK_NULL_HANDLE) {
    vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, timestamp_query_pool_, 1);
  }

  check_vk(vkEndCommandBuffer(cmd), "vkEndCommandBuffer");

  check_vk(vkResetFences(device_, 1, &fence_), "vkResetFences");

  VkSubmitInfo submit{};
  submit.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
  submit.commandBufferCount = 1;
  submit.pCommandBuffers = &cmd;

  const auto t0 = std::chrono::steady_clock::now();
  check_vk(vkQueueSubmit(compute_queue_, 1, &submit, fence_), "vkQueueSubmit");
  check_vk(vkWaitForFences(device_, 1, &fence_, VK_TRUE, UINT64_MAX), "vkWaitForFences");
  const auto t1 = std::chrono::steady_clock::now();

  DispatchTiming timing{};
  timing.host_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();

  if (timestamp_query_pool_ != VK_NULL_HANDLE) {
    uint64_t timestamps[2] = {0, 0};
    VkResult qres = vkGetQueryPoolResults(
        device_,
        timestamp_query_pool_,
        0,
        2,
        sizeof(timestamps),
        timestamps,
        sizeof(uint64_t),
        VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT);
    if (qres == VK_SUCCESS && timestamps[1] >= timestamps[0]) {
      const double ns = static_cast<double>(timestamps[1] - timestamps[0]) *
                        static_cast<double>(active_device_info_.timestamp_period_ns);
      timing.gpu_ms = ns * 1e-6;
    }
  }

  vkFreeCommandBuffers(device_, command_pool_, 1, &cmd);
  vkFreeDescriptorSets(device_, descriptor_pool_, 1, &desc_set);
  return timing;
}

DispatchTiming VulkanContext::dispatch_batch_sync(
    const std::vector<BatchDispatchItem>& items) const {
  if (items.empty()) {
    return DispatchTiming{};
  }

  std::vector<VkDescriptorSet> desc_sets;
  desc_sets.reserve(items.size());

  VkCommandBufferAllocateInfo cb_alloc{};
  cb_alloc.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
  cb_alloc.commandPool = command_pool_;
  cb_alloc.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
  cb_alloc.commandBufferCount = 1;

  VkCommandBuffer cmd = VK_NULL_HANDLE;
  check_vk(vkAllocateCommandBuffers(device_, &cb_alloc, &cmd), "vkAllocateCommandBuffers(batch)");

  VkCommandBufferBeginInfo begin_info{};
  begin_info.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
  begin_info.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
  check_vk(vkBeginCommandBuffer(cmd, &begin_info), "vkBeginCommandBuffer(batch)");

  if (timestamp_query_pool_ != VK_NULL_HANDLE) {
    vkCmdResetQueryPool(cmd, timestamp_query_pool_, 0, 2);
    vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, timestamp_query_pool_, 0);
  }

  for (size_t idx = 0; idx < items.size(); ++idx) {
    const auto& item = items[idx];
    const ComputePipeline& pipeline = *item.pipeline;
    if (item.buffers.size() != pipeline.binding_count) {
      throw std::runtime_error("Batch buffer count does not match pipeline binding count.");
    }

    VkDescriptorSetAllocateInfo ds_alloc{};
    ds_alloc.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
    ds_alloc.descriptorPool = descriptor_pool_;
    ds_alloc.descriptorSetCount = 1;
    ds_alloc.pSetLayouts = &pipeline.descriptor_set_layout;

    VkDescriptorSet desc_set = VK_NULL_HANDLE;
    check_vk(vkAllocateDescriptorSets(device_, &ds_alloc, &desc_set),
             "vkAllocateDescriptorSets(batch)");
    desc_sets.push_back(desc_set);

    std::vector<VkDescriptorBufferInfo> buf_infos(item.buffers.size());
    std::vector<VkWriteDescriptorSet> writes(item.buffers.size());
    for (size_t i = 0; i < item.buffers.size(); ++i) {
      buf_infos[i].buffer = item.buffers[i]->handle;
      buf_infos[i].offset = 0;
      buf_infos[i].range = item.buffers[i]->size;

      writes[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
      writes[i].dstSet = desc_set;
      writes[i].dstBinding = static_cast<uint32_t>(i);
      writes[i].descriptorCount = 1;
      writes[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
      writes[i].pBufferInfo = &buf_infos[i];
    }
    vkUpdateDescriptorSets(
        device_, static_cast<uint32_t>(writes.size()), writes.data(), 0, nullptr);

    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline.pipeline);
    vkCmdBindDescriptorSets(
        cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline.pipeline_layout, 0, 1, &desc_set, 0, nullptr);
    if (!item.push_constants.empty()) {
      vkCmdPushConstants(
          cmd,
          pipeline.pipeline_layout,
          VK_SHADER_STAGE_COMPUTE_BIT,
          0,
          static_cast<uint32_t>(item.push_constants.size()),
          item.push_constants.data());
    }
    vkCmdDispatch(cmd, item.group_count_x, item.group_count_y, item.group_count_z);

    VkMemoryBarrier barrier{};
    barrier.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
    barrier.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
    barrier.dstAccessMask = (idx + 1 == items.size())
                                ? (VK_ACCESS_HOST_READ_BIT | VK_ACCESS_SHADER_READ_BIT)
                                : (VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT);
    vkCmdPipelineBarrier(
        cmd,
        VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
        (idx + 1 == items.size())
            ? (VK_PIPELINE_STAGE_HOST_BIT | VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT)
            : VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
        0,
        1,
        &barrier,
        0,
        nullptr,
        0,
        nullptr);
  }

  if (timestamp_query_pool_ != VK_NULL_HANDLE) {
    vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, timestamp_query_pool_, 1);
  }

  check_vk(vkEndCommandBuffer(cmd), "vkEndCommandBuffer(batch)");
  check_vk(vkResetFences(device_, 1, &fence_), "vkResetFences(batch)");

  VkSubmitInfo submit{};
  submit.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
  submit.commandBufferCount = 1;
  submit.pCommandBuffers = &cmd;

  const auto t0 = std::chrono::steady_clock::now();
  check_vk(vkQueueSubmit(compute_queue_, 1, &submit, fence_), "vkQueueSubmit(batch)");
  check_vk(vkWaitForFences(device_, 1, &fence_, VK_TRUE, UINT64_MAX), "vkWaitForFences(batch)");
  const auto t1 = std::chrono::steady_clock::now();

  DispatchTiming timing{};
  timing.host_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();

  if (timestamp_query_pool_ != VK_NULL_HANDLE) {
    uint64_t timestamps[2] = {0, 0};
    VkResult qres = vkGetQueryPoolResults(
        device_,
        timestamp_query_pool_,
        0,
        2,
        sizeof(timestamps),
        timestamps,
        sizeof(uint64_t),
        VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT);
    if (qres == VK_SUCCESS && timestamps[1] >= timestamps[0]) {
      const double ns = static_cast<double>(timestamps[1] - timestamps[0]) *
                        static_cast<double>(active_device_info_.timestamp_period_ns);
      timing.gpu_ms = ns * 1e-6;
    }
  }

  vkFreeCommandBuffers(device_, command_pool_, 1, &cmd);
  if (!desc_sets.empty()) {
    vkFreeDescriptorSets(
        device_, descriptor_pool_, static_cast<uint32_t>(desc_sets.size()), desc_sets.data());
  }
  return timing;
}

}  // namespace qublox::vk
