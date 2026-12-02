# Build the ordered-exp prefill image for BMG. Use the same kernel source
# and retain the JIT path for a matched comparison in the resulting binary.
if(STRATA_PORTABLE OR STRATA_SYCL_DEVICE_ARCH)
  message(FATAL_ERROR "QSA BF16 prefix AOT requires a local build with the shared SYCL target unset")
endif()

add_library(strata_qsa_prefill_prefix_aot OBJECT src/kernels/sycl/qsa_bf16_prefix.cpp)
set_property(SOURCE src/kernels/sycl/qsa_bf16_prefix.cpp APPEND PROPERTY COMPILE_DEFINITIONS
  "$<$<STREQUAL:$<TARGET_PROPERTY:NAME>,strata_kernels>:STRATA_QSA_ORDERED_EXP_EXTERNAL>")
target_compile_definitions(strata_qsa_prefill_prefix_aot PRIVATE STRATA_QSA_ORDERED_EXP_ONLY)
target_link_libraries(strata_qsa_prefill_prefix_aot PRIVATE strata_core strata_artifact strata_warnings)
target_compile_features(strata_qsa_prefill_prefix_aot PRIVATE cxx_std_20)
target_compile_options(strata_qsa_prefill_prefix_aot PRIVATE
  -fsycl-targets=spir64_gen "SHELL:-Xsycl-target-backend=spir64_gen \"-device bmg-g21-a0\"")

execute_process(COMMAND "${CMAKE_CXX_COMPILER}" -print-prog-name=clang-offload-bundler
  OUTPUT_VARIABLE _qsa_prefix_bundler OUTPUT_STRIP_TRAILING_WHITESPACE
  COMMAND_ERROR_IS_FATAL ANY)
if(NOT IS_ABSOLUTE "${_qsa_prefix_bundler}" OR NOT EXISTS "${_qsa_prefix_bundler}")
  message(FATAL_ERROR "SYCL compiler did not resolve an installed clang-offload-bundler")
endif()
execute_process(COMMAND "${CMAKE_CXX_COMPILER}" -dumpmachine
  OUTPUT_VARIABLE _qsa_prefix_host_triple OUTPUT_STRIP_TRAILING_WHITESPACE
  COMMAND_ERROR_IS_FATAL ANY)

set(_qsa_prefix_image "${CMAKE_CURRENT_BINARY_DIR}/strata_qsa_prefill_prefix_image.o")
set(_qsa_prefix_host "${CMAKE_CURRENT_BINARY_DIR}/strata_qsa_prefill_prefix_host.o")
add_custom_command(OUTPUT "${_qsa_prefix_image}" "${_qsa_prefix_host}"
  COMMAND "${CMAKE_CXX_COMPILER}" -O3 -fsycl -fsycl-targets=spir64_gen -fsycl-link
    -fno-fast-math -ffp-contract=off -fsycl-id-queries-range=size_t
    -Xsycl-target-backend=spir64_gen "-device bmg-g21-a0"
    $<TARGET_OBJECTS:strata_qsa_prefill_prefix_aot> -o "${_qsa_prefix_image}"
  COMMAND "${_qsa_prefix_bundler}" -unbundle -type=o
    "-targets=host-${_qsa_prefix_host_triple}"
    "-input=$<TARGET_OBJECTS:strata_qsa_prefill_prefix_aot>"
    "-output=${_qsa_prefix_host}"
  DEPENDS strata_qsa_prefill_prefix_aot $<TARGET_OBJECTS:strata_qsa_prefill_prefix_aot>
  COMMAND_EXPAND_LISTS VERBATIM)
add_custom_target(strata_qsa_prefill_prefix_image DEPENDS "${_qsa_prefix_image}" "${_qsa_prefix_host}")
add_dependencies(strata_kernels strata_qsa_prefill_prefix_image)
set_source_files_properties("${_qsa_prefix_host}" PROPERTIES EXTERNAL_OBJECT TRUE GENERATED TRUE)
# Keep host references in the archive, but link the registration object
# directly so the linker always includes its initialization.
target_sources(strata_kernels PRIVATE "${_qsa_prefix_host}")
target_link_libraries(strata_kernels INTERFACE "${_qsa_prefix_image}")
