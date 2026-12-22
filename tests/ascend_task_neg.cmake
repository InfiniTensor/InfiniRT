# Optional test-only kernel for machines without the precompiled OPP kernels.
# Use the host compiler's libstdc++ search paths, as bisheng can otherwise
# select a GCC installation without its matching C++ headers.
find_program(ASCEND_BISHENG bisheng REQUIRED)
execute_process(COMMAND "${CMAKE_CXX_COMPILER}" -print-libgcc-file-name
                OUTPUT_VARIABLE _libgcc OUTPUT_STRIP_TRAILING_WHITESPACE)
get_filename_component(_gcc_dir "${_libgcc}" DIRECTORY)
set(_system_includes)
foreach(dir IN LISTS CMAKE_CXX_IMPLICIT_INCLUDE_DIRECTORIES)
    if(dir MATCHES "/c[+][+]/" OR dir MATCHES "/include/[^/]+-linux-gnu$")
        list(APPEND _system_includes -isystem "${dir}")
    endif()
endforeach()

set(_tik "${ASCEND_HOME}/tools/tikcpp/tikcfw")
set(_kernel "${CMAKE_CURRENT_SOURCE_DIR}/ascend_task_neg.cpp")
set(_neg "${CMAKE_CURRENT_BINARY_DIR}/libinfinirt_test_neg.so")
add_custom_command(OUTPUT "${_neg}"
    COMMAND "${ASCEND_BISHENG}" -x cce "--cce-aicore-arch=${INFINI_RT_TEST_ASCENDC_ARCH}"
            ${_system_includes} "-L${_gcc_dir}" "-B${_gcc_dir}"
            -O2 -fPIC -shared -std=c++17 "-I${ASCEND_HOME}/include"
            "-I${_tik}" "-I${_tik}/impl" "-I${_tik}/interface" "${_kernel}"
            "-L${ASCEND_HOME}/lib64" -lruntime -lascendcl -o "${_neg}"
    DEPENDS "${_kernel}" VERBATIM)
add_custom_target(ascend_test_kernel DEPENDS "${_neg}")
add_dependencies(test_ascend_extensions ascend_test_kernel)
target_compile_definitions(test_ascend_extensions PRIVATE INFINI_RT_TEST_ASCENDC_NEG)
target_link_libraries(test_ascend_extensions PRIVATE "${_neg}")
