// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 void (voidrobot)

#include "qublox/vulkan/vk_context.hpp"

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using qublox::vk::Buffer;
using qublox::vk::ComputePipeline;
using qublox::vk::DispatchTiming;
using qublox::vk::VulkanContext;
using qublox::vk::VulkanDeviceInfo;

std::string mem_flags_to_string(VkMemoryPropertyFlags flags) {
  std::string out;
  auto append = [&](const char* s) {
    if (!out.empty())
      out += "|";
    out += s;
  };
  if (flags & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT)
    append("DEVICE_LOCAL");
  if (flags & VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT)
    append("HOST_VISIBLE");
  if (flags & VK_MEMORY_PROPERTY_HOST_COHERENT_BIT)
    append("HOST_COHERENT");
  if (flags & VK_MEMORY_PROPERTY_HOST_CACHED_BIT)
    append("HOST_CACHED");
  if (flags & VK_MEMORY_PROPERTY_LAZILY_ALLOCATED_BIT)
    append("LAZILY_ALLOCATED");
  return out.empty() ? "NONE" : out;
}

std::string subgroup_ops_to_string(VkSubgroupFeatureFlags flags) {
  std::string out;
  auto append = [&](const char* s) {
    if (!out.empty())
      out += ",";
    out += s;
  };
  if (flags & VK_SUBGROUP_FEATURE_BASIC_BIT)
    append("BASIC");
  if (flags & VK_SUBGROUP_FEATURE_VOTE_BIT)
    append("VOTE");
  if (flags & VK_SUBGROUP_FEATURE_ARITHMETIC_BIT)
    append("ARITHMETIC");
  if (flags & VK_SUBGROUP_FEATURE_BALLOT_BIT)
    append("BALLOT");
  if (flags & VK_SUBGROUP_FEATURE_SHUFFLE_BIT)
    append("SHUFFLE");
  if (flags & VK_SUBGROUP_FEATURE_SHUFFLE_RELATIVE_BIT)
    append("SHUFFLE_REL");
  if (flags & VK_SUBGROUP_FEATURE_CLUSTERED_BIT)
    append("CLUSTERED");
  if (flags & VK_SUBGROUP_FEATURE_QUAD_BIT)
    append("QUAD");
  return out.empty() ? "NONE" : out;
}

void print_device_info(const VulkanDeviceInfo& d) {
  std::cout << "  [" << d.index << "] " << d.device_name << " ("
            << qublox::vk::device_type_to_string(d.device_type) << ")\n";
  std::cout << "      Vendor/Device ID   : 0x" << std::hex << d.vendor_id << " / 0x" << d.device_id
            << std::dec << "\n";
  std::cout << "      API Version        : " << d.api_major << "." << d.api_minor << "."
            << d.api_patch << "\n";
  std::cout << "      Driver             : " << d.driver_name << " | " << d.driver_info
            << " (raw=0x" << std::hex << d.driver_version << std::dec << ")\n";
  std::cout << "      Compute Queue      : family=" << d.compute_queue_family
            << ", count=" << d.compute_queue_count
            << ", timestampValidBits=" << d.timestamp_valid_bits
            << ", timestampPeriodNs=" << d.timestamp_period_ns << "\n";
  std::cout << "      Compute Limits     : sharedMem=" << d.max_compute_shared_memory_size
            << " B, maxInvocations=" << d.max_compute_work_group_invocations << ", maxWGSize=["
            << d.max_compute_work_group_size[0] << "," << d.max_compute_work_group_size[1] << ","
            << d.max_compute_work_group_size[2]
            << "], maxStorageBuf=" << (d.max_storage_buffer_range / (1024ull * 1024ull))
            << " MiB\n";
  std::cout << "      Subgroup           : size=" << d.subgroup_size << ", computeStage="
            << ((d.subgroup_supported_stages & VK_SHADER_STAGE_COMPUTE_BIT) ? "YES" : "NO")
            << ", ops=[" << subgroup_ops_to_string(d.subgroup_supported_operations) << "]\n";
  std::cout << "      UMA (DEV|HOST)     : " << (d.has_uma_host_visible_device_local ? "YES" : "NO")
            << " (maxHeap=" << (d.uma_heap_size_bytes / (1024ull * 1024ull)) << " MiB)\n";
  std::cout << "      Memory Heaps       :\n";
  for (const auto& h : d.memory_heaps) {
    std::cout << "        heap[" << h.index << "] " << (h.size_bytes / (1024ull * 1024ull))
              << " MiB" << ((h.flags & VK_MEMORY_HEAP_DEVICE_LOCAL_BIT) ? " (DEVICE_LOCAL)" : "")
              << "\n";
  }
  std::cout << "      Memory Types       :\n";
  for (const auto& mt : d.memory_types) {
    std::cout << "        type[" << mt.index << "] heap=" << mt.heap_index << " "
              << mem_flags_to_string(mt.property_flags) << "\n";
  }
  std::cout << "      Extensions         :\n";
  std::cout << "        VK_EXT_external_memory_dma_buf : "
            << (d.ext_external_memory_dma_buf ? "YES" : "NO") << "\n";
  std::cout << "        VK_EXT_shader_atomic_float     : "
            << (d.ext_shader_atomic_float ? "YES" : "NO") << "\n";
  std::cout << "        VK_KHR_buffer_device_address   : "
            << (d.khr_buffer_device_address ? "YES" : "NO")
            << " (feature=" << (d.feature_buffer_device_address ? "YES" : "NO") << ")\n";
  std::cout << "        VK_KHR_shader_float16_int8     : "
            << (d.khr_shader_float16_int8 ? "YES" : "NO")
            << " (fp16=" << (d.feature_shader_float16 ? "YES" : "NO")
            << ", int8=" << (d.feature_shader_int8 ? "YES" : "NO") << ")\n";
  std::cout << "        VK_KHR_16bit_storage           : " << (d.khr_16bit_storage ? "YES" : "NO")
            << "\n";
  std::cout << "        VK_KHR_8bit_storage            : " << (d.khr_8bit_storage ? "YES" : "NO")
            << "\n";
  std::cout << "        VK_KHR_timeline_semaphore      : "
            << (d.khr_timeline_semaphore ? "YES" : "NO")
            << " (feature=" << (d.feature_timeline_semaphore ? "YES" : "NO") << ")\n";
  std::cout << "        VK_EXT_memory_budget           : " << (d.ext_memory_budget ? "YES" : "NO")
            << "\n";
}

double median(std::vector<double> v) {
  std::sort(v.begin(), v.end());
  const size_t n = v.size();
  if (n == 0)
    return 0.0;
  return (n % 2 == 1) ? v[n / 2] : 0.5 * (v[n / 2 - 1] + v[n / 2]);
}

void run_ssbo_bandwidth_bench(const VulkanContext& ctx, size_t size_mib) {
  const size_t bytes = size_mib * 1024ull * 1024ull;
  const auto num_vec4 = static_cast<uint32_t>(bytes / 16ull);

  Buffer src = ctx.create_storage_buffer(bytes, true);
  Buffer dst = ctx.create_storage_buffer(bytes, true);

  auto* src_u32 = static_cast<uint32_t*>(src.mapped);
  const size_t num_u32 = bytes / sizeof(uint32_t);
  for (size_t i = 0; i < num_u32; ++i) {
    src_u32[i] = static_cast<uint32_t>(i * 2654435761u);
  }
  std::memset(dst.mapped, 0, bytes);

  const auto spv = qublox::vk::resolve_shader_path("benchmarks/ssbo_copy.comp.spv");
  ComputePipeline pipe = ctx.create_compute_pipeline(spv, 2, sizeof(uint32_t));

  const uint32_t groups_x = (num_vec4 + 255u) / 256u;

  constexpr int kWarmup = 5;
  constexpr int kIters = 30;
  for (int i = 0; i < kWarmup; ++i) {
    ctx.dispatch_sync(pipe, {&src, &dst}, &num_vec4, sizeof(num_vec4), groups_x);
  }

  std::vector<double> host_ms;
  std::vector<double> gpu_ms;
  host_ms.reserve(kIters);
  gpu_ms.reserve(kIters);
  for (int i = 0; i < kIters; ++i) {
    DispatchTiming t = ctx.dispatch_sync(pipe, {&src, &dst}, &num_vec4, sizeof(num_vec4), groups_x);
    host_ms.push_back(t.host_ms);
    if (t.gpu_ms >= 0.0) {
      gpu_ms.push_back(t.gpu_ms);
    }
  }

  // Verify copy correctness
  const auto* dst_u32 = static_cast<const uint32_t*>(dst.mapped);
  size_t mismatches = 0;
  for (size_t i = 0; i < num_u32; ++i) {
    if (dst_u32[i] != src_u32[i]) {
      ++mismatches;
      if (mismatches >= 5)
        break;
    }
  }

  // Total traffic = read bytes + write bytes = 2 * bytes
  const double total_gb = (2.0 * static_cast<double>(bytes)) / 1e9;
  const double med_host = median(host_ms);
  const double bw_host = total_gb / (med_host * 1e-3);

  std::cout << std::fixed << std::setprecision(3);
  std::cout << "  SSBO Copy (" << size_mib << " MiB x 2 = " << (2 * size_mib)
            << " MiB traffic, mem=" << mem_flags_to_string(src.memory_properties) << "):\n";
  std::cout << "    Host median : " << med_host << " ms (" << bw_host << " GB/s)\n";
  if (!gpu_ms.empty()) {
    const double med_gpu = median(gpu_ms);
    const double bw_gpu = total_gb / (med_gpu * 1e-3);
    std::cout << "    GPU  median : " << med_gpu << " ms (" << bw_gpu << " GB/s)\n";
  } else {
    std::cout << "    GPU  median : N/A (timestamps unavailable)\n";
  }
  std::cout << "    Verify      : " << (mismatches == 0 ? "PASS" : "FAIL") << "\n";

  ctx.destroy_compute_pipeline(pipe);
  ctx.destroy_buffer(dst);
  ctx.destroy_buffer(src);

  if (mismatches != 0) {
    throw std::runtime_error("SSBO copy verification failed!");
  }
}

void run_atomic_cas_bench(const VulkanContext& ctx, const char* label, uint32_t num_buckets,
                          uint32_t num_threads, uint32_t iterations) {
  struct PushConstants {
    uint32_t num_threads;
    uint32_t bucket_mask;
    uint32_t iterations;
  } pc{num_threads, num_buckets - 1u, iterations};

  Buffer table = ctx.create_storage_buffer(num_buckets * sizeof(uint32_t), true);
  Buffer stats = ctx.create_storage_buffer(2 * sizeof(uint32_t), true);

  const auto spv = qublox::vk::resolve_shader_path("benchmarks/atomic_cas.comp.spv");
  ComputePipeline pipe = ctx.create_compute_pipeline(spv, 2, sizeof(PushConstants));

  const uint32_t groups_x = (num_threads + 255u) / 256u;
  constexpr int kWarmup = 3;
  constexpr int kRuns = 15;

  for (int i = 0; i < kWarmup; ++i) {
    std::memset(table.mapped, 0, table.size);
    std::memset(stats.mapped, 0, stats.size);
    ctx.dispatch_sync(pipe, {&table, &stats}, &pc, sizeof(pc), groups_x);
  }

  std::vector<double> host_ms;
  std::vector<double> gpu_ms;
  uint32_t last_completed = 0;
  uint32_t last_retries = 0;

  for (int i = 0; i < kRuns; ++i) {
    std::memset(table.mapped, 0, table.size);
    std::memset(stats.mapped, 0, stats.size);
    DispatchTiming t = ctx.dispatch_sync(pipe, {&table, &stats}, &pc, sizeof(pc), groups_x);
    host_ms.push_back(t.host_ms);
    if (t.gpu_ms >= 0.0) {
      gpu_ms.push_back(t.gpu_ms);
    }
    const auto* st = static_cast<const uint32_t*>(stats.mapped);
    last_completed = st[0];
    last_retries = st[1];
  }

  const auto* slots = static_cast<const uint32_t*>(table.mapped);
  uint64_t slot_sum = 0;
  for (uint32_t i = 0; i < num_buckets; ++i) {
    slot_sum += slots[i];
  }
  const uint64_t expected_ops = static_cast<uint64_t>(num_threads) * iterations;
  const bool ok = (last_completed == expected_ops) && (slot_sum == expected_ops);

  const double med_host = median(host_ms);
  const double host_mops = (static_cast<double>(expected_ops) / 1e6) / (med_host * 1e-3);
  const double retry_ratio = static_cast<double>(last_retries) / static_cast<double>(expected_ops);

  std::cout << std::fixed << std::setprecision(3);
  std::cout << "  Atomic CAS [" << label << "] (buckets=" << num_buckets << ", ops=" << expected_ops
            << "):\n";
  std::cout << "    Host median : " << med_host << " ms (" << host_mops << " Mops/s)\n";
  if (!gpu_ms.empty()) {
    const double med_gpu = median(gpu_ms);
    const double gpu_mops = (static_cast<double>(expected_ops) / 1e6) / (med_gpu * 1e-3);
    std::cout << "    GPU  median : " << med_gpu << " ms (" << gpu_mops << " Mops/s)\n";
  } else {
    std::cout << "    GPU  median : N/A\n";
  }
  std::cout << "    Retries     : " << last_retries << " (" << retry_ratio << " retries/op)\n";
  std::cout << "    Verify      : " << (ok ? "PASS" : "FAIL") << " (completed=" << last_completed
            << ", slotSum=" << slot_sum << ")\n";

  ctx.destroy_compute_pipeline(pipe);
  ctx.destroy_buffer(stats);
  ctx.destroy_buffer(table);

  if (!ok) {
    throw std::runtime_error("Atomic CAS verification failed!");
  }
}

}  // namespace

int main(int argc, char** argv) {
  try {
    qublox::vk::ContextOptions opts{};
    opts.enable_validation = false;  // Disable validation overhead during microbenchmarking.

    for (int i = 1; i < argc; ++i) {
      std::string arg = argv[i];
      if (arg == "--device" && i + 1 < argc) {
        opts.device_index = std::stoi(argv[++i]);
      } else if (arg == "--validation") {
        opts.enable_validation = true;
      }
    }

    VulkanContext ctx(opts);

    std::cout << "=== QUBLOX PHASE 0 VULKAN CAPABILITY REPORT ===\n";
    std::cout << "Validation Layer: " << (ctx.validation_enabled() ? "ENABLED" : "DISABLED")
              << "\n";
    std::cout << "Detected Physical Devices (" << ctx.all_devices().size() << "):\n";
    for (const auto& d : ctx.all_devices()) {
      print_device_info(d);
    }

    std::cout << "\n=== ACTIVE DEVICE: [" << ctx.device_info().index << "] "
              << ctx.device_info().device_name << " ===\n";

    std::cout << "\n=== BENCHMARK 1: SSBO STREAMING BANDWIDTH ===\n";
    run_ssbo_bandwidth_bench(ctx, 16);
    run_ssbo_bandwidth_bench(ctx, 64);

    std::cout << "\n=== BENCHMARK 2: ATOMIC COMPARE-AND-SWAP (HASH MAP CONTENTION) ===\n";
    run_atomic_cas_bench(ctx, "Low Contention", 262144u, 262144u, 4u);
    run_atomic_cas_bench(ctx, "Medium Contention", 4096u, 65536u, 4u);
    run_atomic_cas_bench(ctx, "High Contention", 64u, 16384u, 4u);

    std::cout << "\nPhase 0 benchmark completed successfully.\n";
    return 0;
  } catch (const std::exception& e) {
    std::cerr << "ERROR: " << e.what() << "\n";
    return 1;
  }
}
