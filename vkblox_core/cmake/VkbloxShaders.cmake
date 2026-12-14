# Locate a GLSL-to-SPIR-V compiler: prefer glslc, fall back to glslangValidator.
find_program(VKBLOX_GLSLC_EXECUTABLE NAMES glslc)
find_program(VKBLOX_GLSLANG_EXECUTABLE NAMES glslangValidator)

if(VKBLOX_GLSLC_EXECUTABLE)
  set(VKBLOX_SHADER_COMPILER_KIND "glslc")
  message(STATUS "vkblox_core: using glslc at ${VKBLOX_GLSLC_EXECUTABLE}")
elseif(VKBLOX_GLSLANG_EXECUTABLE)
  set(VKBLOX_SHADER_COMPILER_KIND "glslangValidator")
  message(STATUS "vkblox_core: using glslangValidator at ${VKBLOX_GLSLANG_EXECUTABLE}")
else()
  message(FATAL_ERROR "vkblox_core: neither glslc nor glslangValidator was found in PATH.")
endif()

function(vkblox_compile_shader)
  cmake_parse_arguments(ARG "" "INPUT;OUTPUT;OUTPUT_LIST" "" ${ARGN})
  if(NOT ARG_INPUT OR NOT ARG_OUTPUT OR NOT ARG_OUTPUT_LIST)
    message(FATAL_ERROR "vkblox_compile_shader requires INPUT, OUTPUT, and OUTPUT_LIST.")
  endif()

  get_filename_component(OUT_DIR "${ARG_OUTPUT}" DIRECTORY)
  set(SHADER_INCLUDE_DIR "${CMAKE_CURRENT_SOURCE_DIR}/shaders")

  if(VKBLOX_SHADER_COMPILER_KIND STREQUAL "glslc")
    set(COMPILE_CMD
      "${VKBLOX_GLSLC_EXECUTABLE}"
      --target-env=vulkan1.2
      -O
      "-I${SHADER_INCLUDE_DIR}"
      "${ARG_INPUT}"
      -o "${ARG_OUTPUT}"
    )
  else()
    set(COMPILE_CMD
      "${VKBLOX_GLSLANG_EXECUTABLE}"
      -V
      --target-env vulkan1.2
      "-I${SHADER_INCLUDE_DIR}"
      "${ARG_INPUT}"
      -o "${ARG_OUTPUT}"
    )
  endif()

  file(GLOB_RECURSE SHADER_COMMON_HEADERS "${SHADER_INCLUDE_DIR}/common/*.glsl")

  add_custom_command(
    OUTPUT "${ARG_OUTPUT}"
    COMMAND "${CMAKE_COMMAND}" -E make_directory "${OUT_DIR}"
    COMMAND ${COMPILE_CMD}
    DEPENDS "${ARG_INPUT}" ${SHADER_COMMON_HEADERS}
    COMMENT "Compiling SPIR-V shader ${ARG_INPUT}"
    VERBATIM
  )

  set(UPDATED_LIST "${${ARG_OUTPUT_LIST}}" "${ARG_OUTPUT}")
  set(${ARG_OUTPUT_LIST} "${UPDATED_LIST}" PARENT_SCOPE)
endfunction()
