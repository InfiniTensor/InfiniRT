cmake_minimum_required(VERSION 3.22)
project(tensor_bridge LANGUAGES CXX)
find_package(InfiniRT CONFIG REQUIRED)
add_executable(bridge bridge.cc)
target_compile_features(bridge PRIVATE cxx_std_17)
target_include_directories(bridge PRIVATE "${DEPS}/InfiniLM/csrc" "${DEPS}/InfiniTensor/include" "${DEPS}/spdlog" "${DEPS}/json" "${DEPS}/ops")
if(FRAMEWORK_ARCHIVE)
  target_link_libraries(bridge PRIVATE "${FRAMEWORK_ARCHIVE}")
else()
  target_sources(bridge PRIVATE
    "${DEPS}/InfiniLM/csrc/runtime/memory.cc"
    "${DEPS}/InfiniLM/csrc/runtime/dtype.cc"
    "${DEPS}/InfiniLM/csrc/runtime/tensor/tensor.cc"
    "${DEPS}/InfiniLM/csrc/runtime/tensor/view.cc"
    "${DEPS}/InfiniTensor/src/core/blob.cc"
    "${DEPS}/InfiniTensor/src/core/tensor.cc"
    "${DEPS}/InfiniTensor/src/core/tensor_base.cc"
    "${DEPS}/InfiniTensor/src/core/data_type.cc"
    "${DEPS}/InfiniTensor/src/core/graph.cc"
    "${DEPS}/InfiniTensor/src/core/common.cc"
    "${DEPS}/InfiniTensor/src/utils/exception.cc")
  target_compile_options(bridge PRIVATE -ffunction-sections -fdata-sections -fvisibility=hidden -fvisibility-inlines-hidden)
endif()
target_link_libraries(bridge PRIVATE InfiniRT::infinirt)
target_link_options(bridge PRIVATE -Wl,--gc-sections)
if(TORCH_DIR)
  target_sources(bridge PRIVATE torch.cc)
  target_compile_definitions(bridge PRIVATE TEST_ATEN)
  target_include_directories(bridge SYSTEM PRIVATE "${TORCH_DIR}/include")
  target_link_options(bridge PRIVATE -Wl,--no-as-needed "-Wl,-rpath-link,${TORCH_DIR}/../torch.libs")
  foreach(lib torch_cpu c10 torch_cuda c10_cuda torch_hip c10_hip)
    if(EXISTS "${TORCH_DIR}/lib/lib${lib}.so")
      target_link_libraries(bridge PRIVATE "${TORCH_DIR}/lib/lib${lib}.so")
    endif()
  endforeach()
endif()
