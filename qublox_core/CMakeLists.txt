cmake_minimum_required(VERSION 3.22)
project(qublox_core VERSION 0.1.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

option(QUBLOX_BUILD_TESTS "Build qublox_core unit tests" ON)
option(QUBLOX_BUILD_BENCHMARKS "Build qublox_core benchmarks" ON)

include(GNUInstallDirs)
include(CMakePackageConfigHelpers)

find_package(Vulkan REQUIRED)
find_package(PNG REQUIRED)

list(APPEND CMAKE_MODULE_PATH "${CMAKE_CURRENT_SOURCE_DIR}/cmake")
include(QubloxShaders)

# Compile Compute Shaders (Phase 0 + Phase 2)
set(QUBLOX_SHADER_OUTPUT_DIR "${CMAKE_CURRENT_BINARY_DIR}/shaders")
set(QUBLOX_COMPILED_SHADERS)

set(QUBLOX_SHADER_SOURCES
  benchmarks/ssbo_copy.comp
  benchmarks/atomic_cas.comp
  primitives/prefix_sum_block.comp
  primitives/prefix_sum_add.comp
  primitives/stream_compact.comp
  hash/hash_mark_visible.comp
  hash/block_decay.comp
  hash/hash_rehash.comp
  integrators/raycast_alloc.comp
  integrators/tsdf_integrate.comp
  integrators/color_integrate.comp
  esdf/esdf_init.comp
  esdf/esdf_sweep_block.comp
  esdf/esdf_propagate_neighbors.comp
  esdf/esdf_slice_2d.comp
  mesh/marching_cubes_count.comp
  mesh/marching_cubes_emit.comp
  image/depth_preprocess.comp
  image/mask_morph.comp
  integrators/occupancy_integrate.comp
  integrators/occupancy_decay.comp
  integrators/freespace_update.comp
  integrators/tsdf_decay.comp
  integrators/raycast_alloc_lidar.comp
  integrators/tsdf_integrate_lidar.comp
  esdf/esdf_init_combined.comp
  esdf/esdf_squash_2d.comp
  esdf/esdf_edt_2d_pass.comp
)

foreach(SHADER_REL ${QUBLOX_SHADER_SOURCES})
  qublox_compile_shader(
    INPUT "${CMAKE_CURRENT_SOURCE_DIR}/shaders/${SHADER_REL}"
    OUTPUT "${QUBLOX_SHADER_OUTPUT_DIR}/${SHADER_REL}.spv"
    OUTPUT_LIST QUBLOX_COMPILED_SHADERS
  )
endforeach()

add_custom_target(qublox_shaders ALL DEPENDS ${QUBLOX_COMPILED_SHADERS})

# Core library
add_library(qublox_core STATIC
  src/vulkan/vk_context.cpp
  src/gpu/vk_tsdf_mapper.cpp
  src/gpu/vk_esdf_mesh.cpp
  src/gpu/vk_dynamic_mapper.cpp
  src/cpu_ref/cpu_integrators.cpp
  src/io/ply_writer.cpp
  src/datasets/rgbd_loader.cpp
)
add_library(qublox_core::qublox_core ALIAS qublox_core)

add_dependencies(qublox_core qublox_shaders)

target_include_directories(qublox_core
  PUBLIC
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
    $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>
)

target_link_libraries(qublox_core
  PUBLIC
    Vulkan::Vulkan
  PRIVATE
    PNG::PNG
)

target_compile_definitions(qublox_core
  PUBLIC
    QUBLOX_BUILD_SHADER_DIR="${QUBLOX_SHADER_OUTPUT_DIR}"
    QUBLOX_INSTALL_SHADER_DIR="${CMAKE_INSTALL_FULL_DATADIR}/qublox_core/shaders"
)

target_compile_options(qublox_core
  PRIVATE
    -Wall -Wextra -Wpedantic
)

# Benchmarks
if(QUBLOX_BUILD_BENCHMARKS)
  add_executable(qublox_phase0_bench
    benchmarks/vk_phase0_bench.cpp
  )
  target_link_libraries(qublox_phase0_bench PRIVATE qublox_core::qublox_core)
  target_compile_options(qublox_phase0_bench PRIVATE -Wall -Wextra -Wpedantic)

  add_executable(qublox_e2e_bench
    benchmarks/vk_e2e_bench.cpp
  )
  target_link_libraries(qublox_e2e_bench PRIVATE qublox_core::qublox_core)
  target_compile_options(qublox_e2e_bench PRIVATE -Wall -Wextra -Wpedantic)
endif()

# Examples
add_executable(qublox_cpu_oracle
  examples/run_cpu_oracle.cpp
)
target_link_libraries(qublox_cpu_oracle PRIVATE qublox_core::qublox_core)
target_compile_options(qublox_cpu_oracle PRIVATE -Wall -Wextra -Wpedantic)

# Tests
if(QUBLOX_BUILD_TESTS)
  enable_testing()
  add_executable(test_vk_smoke
    tests/test_vk_smoke.cpp
  )
  target_link_libraries(test_vk_smoke PRIVATE qublox_core::qublox_core)
  target_compile_options(test_vk_smoke PRIVATE -Wall -Wextra -Wpedantic)
  add_test(NAME test_vk_smoke COMMAND test_vk_smoke)

  add_executable(test_cpu_oracle
    tests/test_cpu_oracle.cpp
  )
  target_link_libraries(test_cpu_oracle PRIVATE qublox_core::qublox_core)
  target_compile_options(test_cpu_oracle PRIVATE -Wall -Wextra -Wpedantic)
  add_test(NAME test_cpu_oracle COMMAND test_cpu_oracle)

  add_executable(test_vk_tsdf
    tests/test_vk_tsdf.cpp
  )
  target_link_libraries(test_vk_tsdf PRIVATE qublox_core::qublox_core)
  target_compile_options(test_vk_tsdf PRIVATE -Wall -Wextra -Wpedantic)
  add_test(NAME test_vk_tsdf COMMAND test_vk_tsdf)

  add_executable(test_vk_esdf_mesh
    tests/test_vk_esdf_mesh.cpp
  )
  target_link_libraries(test_vk_esdf_mesh PRIVATE qublox_core::qublox_core)
  target_compile_options(test_vk_esdf_mesh PRIVATE -Wall -Wextra -Wpedantic)
  add_test(NAME test_vk_esdf_mesh COMMAND test_vk_esdf_mesh)

  add_executable(test_vk_dynamic
    tests/test_vk_dynamic.cpp
  )
  target_link_libraries(test_vk_dynamic PRIVATE qublox_core::qublox_core)
  target_compile_options(test_vk_dynamic PRIVATE -Wall -Wextra -Wpedantic)
  add_test(NAME test_vk_dynamic COMMAND test_vk_dynamic)

  add_executable(test_core_unit
    tests/test_core_unit.cpp
  )
  target_link_libraries(test_core_unit PRIVATE qublox_core::qublox_core PNG::PNG)
  target_compile_options(test_core_unit PRIVATE -Wall -Wextra -Wpedantic)
  add_test(NAME test_core_unit COMMAND test_core_unit)

  add_executable(test_vk_dynamic_growth
    tests/test_vk_dynamic_growth.cpp
  )
  target_link_libraries(test_vk_dynamic_growth PRIVATE qublox_core::qublox_core)
  target_compile_options(test_vk_dynamic_growth PRIVATE -Wall -Wextra -Wpedantic)
  add_test(NAME test_vk_dynamic_growth COMMAND test_vk_dynamic_growth)
endif()

# Install & Export (supports pure CMake and colcon find_package(qublox_core REQUIRED))
install(TARGETS qublox_core
  EXPORT qublox_coreTargets
  ARCHIVE DESTINATION ${CMAKE_INSTALL_LIBDIR}
  LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR}
  RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR}
)

install(DIRECTORY include/
  DESTINATION ${CMAKE_INSTALL_INCLUDEDIR}
)

install(DIRECTORY "${QUBLOX_SHADER_OUTPUT_DIR}/"
  DESTINATION "${CMAKE_INSTALL_DATADIR}/qublox_core/shaders"
)

install(EXPORT qublox_coreTargets
  FILE qublox_coreTargets.cmake
  NAMESPACE qublox_core::
  DESTINATION "${CMAKE_INSTALL_LIBDIR}/cmake/qublox_core"
)

configure_package_config_file(
  "${CMAKE_CURRENT_SOURCE_DIR}/cmake/qublox_coreConfig.cmake.in"
  "${CMAKE_CURRENT_BINARY_DIR}/qublox_coreConfig.cmake"
  INSTALL_DESTINATION "${CMAKE_INSTALL_LIBDIR}/cmake/qublox_core"
)

write_basic_package_version_file(
  "${CMAKE_CURRENT_BINARY_DIR}/qublox_coreConfigVersion.cmake"
  VERSION ${PROJECT_VERSION}
  COMPATIBILITY SameMajorVersion
)

install(FILES
  "${CMAKE_CURRENT_BINARY_DIR}/qublox_coreConfig.cmake"
  "${CMAKE_CURRENT_BINARY_DIR}/qublox_coreConfigVersion.cmake"
  DESTINATION "${CMAKE_INSTALL_LIBDIR}/cmake/qublox_core"
)
