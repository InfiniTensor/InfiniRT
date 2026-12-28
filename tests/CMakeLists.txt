if(INFINI_RT_BUILD_TESTING)

add_test(NAME test_backend_architecture
         COMMAND "${CMAKE_COMMAND}" -P "${CMAKE_CURRENT_SOURCE_DIR}/test_backend_architecture.cmake")

function(add_infini_rt_test target)
    add_executable(${target} ${ARGN})
    target_link_libraries(${target} PRIVATE infinirt)
    add_test(NAME ${target} COMMAND ${target})
endfunction()

function(add_infini_rt_device_test target)
    add_infini_rt_test(${target} ${ARGN})
    set_tests_properties(${target} PROPERTIES SKIP_RETURN_CODE 77)
endfunction()

function(add_infini_rt_mixed_test target)
    add_infini_rt_device_test(${target} ${target}.cc)
    if(WITH_CPU AND _gpu_backend_count GREATER 0)
        add_test(NAME ${target}_host COMMAND ${target} --host)
        set_tests_properties(${target}_host PROPERTIES TIMEOUT 120
            FAIL_REGULAR_EXPRESSION "retains resources|resources retained|resources quarantined")
    endif()
endfunction()

function(add_infini_rt_backend_runtime_test backend device_type runtime_header
         expect_async_memcpy_success supports_host_memory supports_async_memory
         supports_mem_get_info supports_memset_async supports_stream_wait_event
         supports_event supports_event_elapsed_time)
    string(TOLOWER "${backend}" backend_lower)
    set(target "test_${backend_lower}_runtime")
    add_infini_rt_device_test(${target} test_native_runtime.cc)
    target_compile_definitions(${target}
        PRIVATE
            "INFINI_RT_TEST_BACKEND_NAME=\"${backend}\""
            "INFINI_RT_TEST_DEVICE_TYPE=${device_type}"
            "INFINI_RT_TEST_RUNTIME_HEADER=\"${runtime_header}\""
            "INFINI_RT_TEST_EXPECT_ASYNC_MEMCPY_SUCCESS=${expect_async_memcpy_success}"
            "INFINI_RT_TEST_SUPPORTS_HOST_MEMORY=${supports_host_memory}"
            "INFINI_RT_TEST_SUPPORTS_MEM_GET_INFO=${supports_mem_get_info}"
            "INFINI_RT_TEST_SUPPORTS_MEMSET_ASYNC=${supports_memset_async}"
            "INFINI_RT_TEST_SUPPORTS_STREAM_WAIT_EVENT=${supports_stream_wait_event}"
            "INFINI_RT_TEST_SUPPORTS_EVENT=${supports_event}"
            "INFINI_RT_TEST_SUPPORTS_EVENT_ELAPSED_TIME=${supports_event_elapsed_time}")
    if(supports_async_memory STREQUAL "PROBE")
        target_compile_definitions(${target} PRIVATE INFINI_RT_TEST_PROBE_ASYNC_MEMORY)
    else()
        target_compile_definitions(${target} PRIVATE
            "INFINI_RT_TEST_SUPPORTS_ASYNC_MEMORY=${supports_async_memory}")
    endif()
endfunction()

function(add_infini_rt_backend_graph_test backend device_type)
    string(TOLOWER "${backend}" backend_lower)
    set(target "test_${backend_lower}_graph")
    add_infini_rt_device_test(${target} test_native_graph.cc)
    target_compile_definitions(${target}
        PRIVATE
            "INFINI_RT_TEST_BACKEND_NAME=\"${backend}\""
            "INFINI_RT_TEST_DEVICE_TYPE=${device_type}")
endfunction()

add_infini_rt_test(test_smoke test_smoke.cc)
# Includes standalone device backends without a graph or a device fence.
add_infini_rt_mixed_test(test_memory_defaults)
add_infini_rt_mixed_test(test_stream_allocator)
if(INFINI_RT_BUILD_LEGACY)
    add_infini_rt_device_test(test_legacy_pool ../legacy/test_pool.cc)
    target_include_directories(test_legacy_pool PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
endif()
if(CMAKE_SYSTEM_NAME STREQUAL "Linux")
    set_target_properties(test_memory_defaults PROPERTIES ENABLE_EXPORTS ON)
endif()
add_infini_rt_test(test_completion_batches test_completion_batches.cc)
if(CMAKE_SYSTEM_NAME STREQUAL "Linux" AND (WITH_CPU OR WITH_NVIDIA))
    # Interpose the SDK boundaries in the shared library.
    add_executable(test_storage_retirement test_storage_retirement.cc)
    target_link_libraries(test_storage_retirement PRIVATE infinirt)
    set_target_properties(test_storage_retirement PROPERTIES ENABLE_EXPORTS ON)
    if(WITH_CPU)
        add_test(NAME test_storage_retirement_host
                 COMMAND test_storage_retirement --host)
    endif()
    if(WITH_NVIDIA)
        if(TARGET CUDA::cuda_driver)
            target_link_libraries(test_storage_retirement PRIVATE CUDA::cuda_driver)
            target_compile_definitions(test_storage_retirement PRIVATE INFINI_RT_TEST_CUDA_DRIVER=1)
        endif()
        foreach(policy direct arena on_demand)
            add_test(NAME test_storage_retirement_${policy}
                     COMMAND test_storage_retirement ${policy})
            set_tests_properties(test_storage_retirement_${policy} PROPERTIES
                TIMEOUT 60 SKIP_RETURN_CODE 77
                ENVIRONMENT "INFINIRT_MEMORY_POLICY=${policy};INFINIRT_ARENA_BYTES=1048576")
        endforeach()
    endif()
endif()
if(WITH_CPU)
    add_infini_rt_mixed_test(test_managed)
endif()

# The public-header generator runs at configure time (root CMakeLists.txt);
# this test exercises its output without a device backend.
add_test(NAME test_generate_public_headers
         COMMAND ${Python_EXECUTABLE}
                 ${CMAKE_CURRENT_SOURCE_DIR}/test_generate_public_headers.py)
add_test(NAME test_worker_affinity
         COMMAND ${Python_EXECUTABLE} -B
                 ${CMAKE_CURRENT_SOURCE_DIR}/test_worker_affinity.py)
find_package(Threads REQUIRED)
add_infini_rt_test(test_worker_affinity_native test_worker_affinity.cc)
target_link_libraries(test_worker_affinity_native PRIVATE Threads::Threads)
set_tests_properties(test_worker_affinity_native PROPERTIES SKIP_RETURN_CODE 77)
add_infini_rt_test(test_core test_core.cc)
add_infini_rt_device_test(test_device_guard test_device_guard.cc)
add_infini_rt_test(test_small_vector test_small_vector.cc)
add_infini_rt_test(test_metadata_view test_metadata_view.cc)
add_infini_rt_test(test_shape_strides_storage test_shape_strides_storage.cc)
if(CMAKE_SYSTEM_NAME STREQUAL "Linux")
    add_infini_rt_test(test_resources test_resources.cc)
    add_infini_rt_test(test_tensor_view_allocations
                       test_tensor_view_allocations.cc)
endif()

set(INFINI_RT_TEST_HAS_RUNTIME_BACKEND OFF)

if(WITH_CPU)
    set(INFINI_RT_TEST_HAS_RUNTIME_BACKEND ON)
    if(NOT CMAKE_SYSTEM_NAME STREQUAL "Linux")
        set(_cpu_mem_info 0)
    else()
        set(_cpu_mem_info 1)
    endif()
    add_infini_rt_backend_runtime_test(
        CPU infini::rt::Device::Type::kCpu infini/rt/cpu/runtime_.h
        0 1 0 ${_cpu_mem_info} 0 1 1 1)
endif()

if((WITH_NVIDIA OR WITH_HYGON) AND WITH_CPU AND
   CMAKE_SYSTEM_NAME STREQUAL "Linux" AND CMAKE_READELF)
    add_test(NAME test_driver_dependency COMMAND ${CMAKE_COMMAND}
        -DREADELF=${CMAKE_READELF} -DLIBRARY=$<TARGET_FILE:infinirt>
        -P ${CMAKE_CURRENT_SOURCE_DIR}/check_driver_dependency.cmake)
endif()

if(WITH_HYGON AND CMAKE_SYSTEM_NAME STREQUAL "Linux")
    add_library(hygon_test_plugin SHARED hygon_plugin.cc)
    set_target_properties(hygon_test_plugin PROPERTIES
        CXX_VISIBILITY_PRESET hidden VISIBILITY_INLINES_HIDDEN YES)
    target_link_libraries(hygon_test_plugin PRIVATE infinirt)
    add_infini_rt_device_test(test_hygon_boundaries test_hygon_boundaries.cc)
    target_link_libraries(test_hygon_boundaries PRIVATE hygon_test_plugin
                                                       Threads::Threads
                                                       ${CMAKE_DL_LIBS})
    add_infini_rt_device_test(test_hygon_recovery test_hygon_recovery.cc)
    target_link_libraries(test_hygon_recovery PRIVATE Threads::Threads
                                                     ${CMAKE_DL_LIBS})
    add_library(hygon_partial_driver MODULE hygon_partial_driver.cc)
    target_link_libraries(hygon_partial_driver PRIVATE ${CMAKE_DL_LIBS})
    add_dependencies(test_hygon_recovery hygon_partial_driver)
    foreach(mode sdk missing)
        add_test(NAME test_hygon_partial_${mode}
                 COMMAND test_hygon_recovery $<TARGET_FILE:hygon_partial_driver>
                         ${mode})
        set_tests_properties(test_hygon_partial_${mode} PROPERTIES
                             TIMEOUT 90 SKIP_RETURN_CODE 77)
    endforeach()
    # These fixtures intentionally hide the driver context API.
    set_tests_properties(test_hygon_recovery test_hygon_partial_missing
                         PROPERTIES ENVIRONMENT "INFINIRT_MEMORY_POLICY=direct")
    set_tests_properties(test_hygon_boundaries test_hygon_recovery
                         PROPERTIES TIMEOUT 90)
endif()

if(WITH_NVIDIA)
    if(CMAKE_SYSTEM_NAME STREQUAL "Linux" AND TARGET CUDA::cuda_driver)
        foreach(target test_nvidia_reclaim test_nvidia_batch_recovery)
            add_infini_rt_test(${target} ${target}.cc)
            target_link_libraries(${target} PRIVATE CUDA::cuda_driver
                                  CUDA::cudart Threads::Threads)
            set_target_properties(${target} PROPERTIES ENABLE_EXPORTS ON)
        endforeach()
        add_test(NAME test_nvidia_failed_batches COMMAND test_nvidia_batch_recovery --sealed)
        add_test(NAME test_nvidia_peer_reclaim COMMAND test_nvidia_reclaim --peer)
        set_tests_properties(test_nvidia_reclaim test_nvidia_peer_reclaim
            test_nvidia_batch_recovery test_nvidia_failed_batches PROPERTIES
            # These fixtures hold a physical free open and count SDK calls.
            ENVIRONMENT "INFINIRT_MEMORY_POLICY=direct"
            TIMEOUT 60 SKIP_RETURN_CODE 77
            FAIL_REGULAR_EXPRESSION "retains resources|resources retained|resources quarantined")
    endif()
    if(WITH_CPU AND CMAKE_SYSTEM_NAME STREQUAL "Linux")
        add_infini_rt_test(test_cleanup_backend test_cleanup_backend.cc)
        target_link_libraries(test_cleanup_backend PRIVATE CUDA::cudart Threads::Threads ${CMAKE_DL_LIBS})
        set_target_properties(test_cleanup_backend PROPERTIES ENABLE_EXPORTS ON)
        # Inject failures into physical SDK frees, not logical slice returns.
        set_tests_properties(test_cleanup_backend PROPERTIES TIMEOUT 60 SKIP_RETURN_CODE 77
            ENVIRONMENT "INFINIRT_MEMORY_POLICY=direct")
        add_infini_rt_device_test(test_pool_retry test_pool_retry.cc)
        target_link_libraries(test_pool_retry PRIVATE Threads::Threads)
        if(TARGET CUDA::cuda_driver)
            target_link_libraries(test_pool_retry PRIVATE CUDA::cuda_driver)
            target_compile_definitions(test_pool_retry PRIVATE INFINI_RT_TEST_CUDA_DRIVER=1)
        endif()
        set_tests_properties(test_pool_retry PROPERTIES TIMEOUT 60)
        add_test(NAME test_on_demand_growth COMMAND test_pool_retry --on-demand-grow)
        set_tests_properties(test_on_demand_growth PROPERTIES TIMEOUT 60
            SKIP_RETURN_CODE 77 ENVIRONMENT "INFINIRT_MEMORY_POLICY=on_demand")
        set_target_properties(test_pool_retry PROPERTIES ENABLE_EXPORTS ON)
    endif()
    add_infini_rt_device_test(test_stream_memory_pool_capture
                             test_stream_memory_pool_capture.cc)
    set(INFINI_RT_TEST_HAS_RUNTIME_BACKEND ON)
    add_infini_rt_backend_runtime_test(
        NVIDIA infini::rt::Device::Type::kNvidia
        infini/rt/nvidia/runtime_.h
        1 1 1 1 1 1 1 1)
    add_infini_rt_backend_graph_test(
        NVIDIA infini::rt::Device::Type::kNvidia)
endif()

if(WITH_ILUVATAR)
    set(INFINI_RT_TEST_HAS_RUNTIME_BACKEND ON)
    add_infini_rt_backend_runtime_test(
        ILUVATAR infini::rt::Device::Type::kIluvatar
        infini/rt/iluvatar/runtime_.h
        1 1 1 1 1 1 1 1)
    add_infini_rt_backend_graph_test(
        ILUVATAR infini::rt::Device::Type::kIluvatar)
endif()

if(WITH_HYGON)
    set(INFINI_RT_TEST_HAS_RUNTIME_BACKEND ON)
    add_infini_rt_backend_runtime_test(
        HYGON infini::rt::Device::Type::kHygon
        infini/rt/hygon/runtime_.h
        1 1 PROBE 1 1 1 1 1)
    add_infini_rt_device_test(test_hygon_cuda_runtime test_hygon_cuda_runtime.cu)
    get_target_property(_hygon_runtime_definitions test_hygon_runtime
                        COMPILE_DEFINITIONS)
    target_compile_definitions(test_hygon_cuda_runtime
                               PRIVATE ${_hygon_runtime_definitions})
    add_infini_rt_backend_graph_test(
        HYGON infini::rt::Device::Type::kHygon)
endif()

if(WITH_THEAD)
    set(INFINI_RT_TEST_HAS_RUNTIME_BACKEND ON)
    add_infini_rt_backend_runtime_test(
        THEAD infini::rt::Device::Type::kThead
        infini/rt/thead/runtime_.h
        1 1 1 1 1 1 1 1)
    add_infini_rt_backend_graph_test(
        THEAD infini::rt::Device::Type::kThead)
endif()

if(WITH_METAX)
    set(INFINI_RT_TEST_HAS_RUNTIME_BACKEND ON)
    add_infini_rt_backend_runtime_test(
        METAX infini::rt::Device::Type::kMetax
        infini/rt/metax/runtime_.h
        1 1 PROBE 1 1 1 1 1)
    target_compile_definitions(test_metax_runtime PRIVATE INFINI_RT_TEST_MACA_FALLBACK)
    add_executable(metax_allocation_repro EXCLUDE_FROM_ALL metax_allocation_repro.cc)
    target_link_libraries(metax_allocation_repro PRIVATE infinirt)
    add_infini_rt_backend_graph_test(
        METAX infini::rt::Device::Type::kMetax)
endif()

if(WITH_MARS)
    set(INFINI_RT_TEST_HAS_RUNTIME_BACKEND ON)
    add_infini_rt_backend_runtime_test(
        MARS infini::rt::Device::Type::kMars
        infini/rt/mars/runtime_.h
        1 1 1 1 1 1 1 1)
    add_infini_rt_backend_graph_test(
        MARS infini::rt::Device::Type::kMars)
endif()

if(WITH_MOORE)
    set(INFINI_RT_TEST_HAS_RUNTIME_BACKEND ON)
    add_infini_rt_backend_runtime_test(
        MOORE infini::rt::Device::Type::kMoore
        infini/rt/moore/runtime_.h
        1 1 0 1 1 1 1 1)
    add_infini_rt_backend_graph_test(
        MOORE infini::rt::Device::Type::kMoore)
endif()

if(WITH_CAMBRICON)
    set(INFINI_RT_TEST_HAS_RUNTIME_BACKEND ON)
    add_infini_rt_backend_runtime_test(
        CAMBRICON infini::rt::Device::Type::kCambricon
        infini/rt/cambricon/runtime_.h
        1 1 PROBE 1 1 1 1 1)
    add_infini_rt_backend_graph_test(
        CAMBRICON infini::rt::Device::Type::kCambricon)
    if(CMAKE_SYSTEM_NAME STREQUAL "Linux")
        add_infini_rt_test(test_cambricon_pool_probe test_cambricon_pool_probe.cc)
        set_target_properties(test_cambricon_pool_probe PROPERTIES ENABLE_EXPORTS ON)
    endif()
endif()

if(WITH_ASCEND)
    find_package(Threads REQUIRED)
    add_infini_rt_device_test(test_ascend_context test_ascend_context.cc)
    target_link_libraries(test_ascend_context PRIVATE Threads::Threads)
    set(INFINI_RT_TEST_HAS_RUNTIME_BACKEND ON)
    add_infini_rt_backend_runtime_test(
        ASCEND infini::rt::Device::Type::kAscend
        infini/rt/ascend/runtime_.h
        1 1 0 1 1 1 1 1)
    add_infini_rt_backend_graph_test(
        ASCEND infini::rt::Device::Type::kAscend)
endif()

if(INFINI_RT_TEST_HAS_RUNTIME_BACKEND)
    find_package(Threads REQUIRED)
endif()

foreach(backend HYGON METAX CAMBRICON ASCEND)
    if(WITH_${backend})
        string(TOLOWER "${backend}" backend_lower)
        add_infini_rt_device_test(test_extensions test_extensions.cc)
        add_infini_rt_device_test(test_${backend_lower}_extensions test_${backend_lower}_extensions.cc)
        target_link_libraries(test_${backend_lower}_extensions PRIVATE Threads::Threads ${CMAKE_DL_LIBS})
    endif()
endforeach()

if(WITH_ASCEND)
    add_test(NAME test_ascend_task_update COMMAND test_ascend_extensions --task-update)
    set_tests_properties(test_ascend_task_update PROPERTIES SKIP_RETURN_CODE 77)
    option(INFINI_RT_TEST_REQUIRE_ASCEND_RI
           "Require CANN RI capture and task update on the test device" OFF)
    if(INFINI_RT_TEST_REQUIRE_ASCEND_RI)
        target_compile_definitions(test_ascend_extensions PRIVATE
            INFINI_RT_TEST_REQUIRE_ASCEND_RI)
    endif()
    set(INFINI_RT_TEST_ASCENDC_ARCH "" CACHE STRING
        "Compile a test kernel instead of using ACLNN Neg (e.g. dav-c220)")
    if(INFINI_RT_TEST_ASCENDC_ARCH)
        include(ascend_task_neg.cmake)
    endif()
endif()

if(WITH_CAMBRICON)
    option(INFINI_RT_TEST_REQUIRE_CAMBRICON_POOL
           "Require CNRT async allocation on the test device" OFF)
    if(INFINI_RT_TEST_REQUIRE_CAMBRICON_POOL)
        target_compile_definitions(test_cambricon_extensions PRIVATE
            INFINI_RT_TEST_REQUIRE_CAMBRICON_POOL)
    endif()
endif()

if(INFINI_RT_TEST_HAS_RUNTIME_BACKEND)
    add_infini_rt_device_test(test_runtime_dispatch test_runtime_dispatch.cc)
    if(WITH_NVIDIA OR WITH_METAX OR WITH_CAMBRICON OR WITH_ASCEND OR WITH_HYGON)
        add_infini_rt_device_test(test_arena_concurrency test_arena_concurrency.cc)
        target_link_libraries(test_arena_concurrency PRIVATE Threads::Threads)
        add_infini_rt_device_test(test_graph_lifecycle test_graph_lifecycle.cc)
        if(WITH_NVIDIA OR WITH_HYGON)
            target_sources(test_graph_lifecycle PRIVATE graph_neg.cu)
        elseif(WITH_ASCEND)
            target_link_libraries(test_graph_lifecycle PRIVATE ${CMAKE_DL_LIBS})
        elseif(WITH_METAX)
            find_library(RT_TEST_MCBLAS mcblas HINTS "${MACA_PATH}/lib")
            if(RT_TEST_MCBLAS AND EXISTS "${MACA_PATH}/include/mcblas/mcblas.h")
                target_compile_definitions(test_graph_lifecycle PRIVATE TEST_MCBLAS)
                target_link_libraries(test_graph_lifecycle PRIVATE ${RT_TEST_MCBLAS})
            endif()
        elseif(WITH_CAMBRICON)
            find_library(RT_TEST_CNNL cnnl HINTS "${NEUWARE_HOME}/lib64")
            if(RT_TEST_CNNL AND EXISTS "${NEUWARE_HOME}/include/cnnl.h")
                target_compile_definitions(test_graph_lifecycle PRIVATE TEST_CNNL)
                target_link_libraries(test_graph_lifecycle PRIVATE ${RT_TEST_CNNL})
            endif()
        endif()
        add_infini_rt_device_test(test_runtime_pipeline test_runtime_pipeline.cc)
        set_tests_properties(test_runtime_pipeline test_graph_lifecycle test_arena_concurrency PROPERTIES TIMEOUT 120
            FAIL_REGULAR_EXPRESSION "retains resources|resources retained|resources quarantined")
    endif()
    add_infini_rt_mixed_test(test_completion)
    target_link_libraries(test_completion PRIVATE Threads::Threads ${CMAKE_DL_LIBS})
    add_infini_rt_mixed_test(test_memory_policy)
    if(WITH_CPU)
        add_infini_rt_test(test_workspace_reuse test_workspace_reuse.cc)
    endif()
    add_infini_rt_mixed_test(test_memory_manager)
    add_infini_rt_mixed_test(test_tensor_core)
    set_tests_properties(test_tensor_core PROPERTIES ENVIRONMENT "INFINIRT_ARENA_BYTES=1048576")
    if(_gpu_backend_count GREATER 0)
        foreach(policy direct on_demand)
            add_test(NAME test_tensor_default_${policy}
                     COMMAND test_tensor_core --default-only)
            set_tests_properties(test_tensor_default_${policy} PROPERTIES
                TIMEOUT 120 SKIP_RETURN_CODE 77
                ENVIRONMENT "INFINIRT_MEMORY_POLICY=${policy}")
        endforeach()
    endif()
    target_link_libraries(test_memory_manager PRIVATE Threads::Threads)
    set_tests_properties(test_memory_manager PROPERTIES
        FAIL_REGULAR_EXPRESSION "retains resources|resources retained|resources quarantined")
    add_infini_rt_mixed_test(test_stream_reuse)
    target_link_libraries(test_stream_reuse PRIVATE Threads::Threads)
    set_tests_properties(test_stream_reuse PROPERTIES
                         TIMEOUT 120
                         FAIL_REGULAR_EXPRESSION "retains resources|resources retained|resources quarantined")
    if(CMAKE_SYSTEM_NAME STREQUAL "Linux")
        set_target_properties(test_completion test_stream_reuse PROPERTIES ENABLE_EXPORTS ON)
        if(WITH_NVIDIA OR (WITH_CPU AND _gpu_backend_count EQUAL 0))
            add_infini_rt_device_test(test_pool_dispatch test_pool_dispatch.cc)
            set_target_properties(test_pool_dispatch PROPERTIES ENABLE_EXPORTS ON)
            set_tests_properties(test_pool_dispatch PROPERTIES TIMEOUT 60)
        endif()
        if(WITH_CPU AND _gpu_backend_count EQUAL 0)
            target_compile_definitions(test_stream_reuse PRIVATE INFINI_RT_TEST_CPU_FAULTS)
            add_infini_rt_test(test_event_dependencies test_event_dependencies.cc)
            set_target_properties(test_event_dependencies PROPERTIES ENABLE_EXPORTS ON)
            add_infini_rt_test(test_pool_pressure test_pool_pressure.cc)
            set_target_properties(test_pool_pressure PROPERTIES ENABLE_EXPORTS ON)
        endif()
        if(WITH_HYGON)
            set_target_properties(test_hygon_boundaries test_hygon_extensions
                                  test_hygon_recovery
                                  PROPERTIES ENABLE_EXPORTS ON)
        endif()
    endif()
    set_tests_properties(test_completion PROPERTIES
                         TIMEOUT 120
                         FAIL_REGULAR_EXPRESSION "resources quarantined")
    add_infini_rt_mixed_test(test_multistream_safety)
    target_link_libraries(test_multistream_safety PRIVATE Threads::Threads)
    set_tests_properties(test_multistream_safety PROPERTIES
                         FAIL_REGULAR_EXPRESSION "resources quarantined")

    if(WITH_CPU)
        target_compile_definitions(test_runtime_dispatch
                                   PRIVATE INFINI_RT_TEST_WITH_CPU=1)
    endif()
    if(WITH_NVIDIA)
        target_compile_definitions(test_runtime_dispatch
                                   PRIVATE INFINI_RT_TEST_WITH_NVIDIA=1)
    endif()
    if(WITH_ILUVATAR)
        target_compile_definitions(test_runtime_dispatch
                                   PRIVATE INFINI_RT_TEST_WITH_ILUVATAR=1)
    endif()
    if(WITH_HYGON)
        target_compile_definitions(test_runtime_dispatch
                                   PRIVATE INFINI_RT_TEST_WITH_HYGON=1)
    endif()
    if(WITH_THEAD)
        target_compile_definitions(test_runtime_dispatch
                                   PRIVATE INFINI_RT_TEST_WITH_THEAD=1)
    endif()
    if(WITH_METAX)
        target_compile_definitions(test_runtime_dispatch
                                   PRIVATE INFINI_RT_TEST_WITH_METAX=1)
    endif()
    if(WITH_MARS)
        target_compile_definitions(test_runtime_dispatch
                                   PRIVATE INFINI_RT_TEST_WITH_MARS=1)
    endif()
    if(WITH_MOORE)
        target_compile_definitions(test_runtime_dispatch
                                   PRIVATE INFINI_RT_TEST_WITH_MOORE=1)
    endif()
    if(WITH_CAMBRICON)
        target_compile_definitions(test_runtime_dispatch
                                   PRIVATE INFINI_RT_TEST_WITH_CAMBRICON=1)
    endif()
    if(WITH_ASCEND)
        target_compile_definitions(test_runtime_dispatch
                                   PRIVATE INFINI_RT_TEST_WITH_ASCEND=1)
    endif()
endif()

set(INFINI_RT_TEST_INSTALL_PREFIX
    "${CMAKE_CURRENT_BINARY_DIR}/install_consumer_prefix")
set(INFINI_RT_TEST_CONSUMER_BINARY
    "${CMAKE_CURRENT_BINARY_DIR}/install_consumer_build")
string(JOIN "," INFINI_RT_TEST_EXPECTED_BACKENDS
       ${INFINI_RT_PUBLIC_HEADER_DEVICES})
set(INFINI_RT_TEST_CONSUMER_BACKEND NONE)
set(INFINI_RT_TEST_CUDATOOLKIT_ROOT "${CUDAToolkit_ROOT}")
set(INFINI_RT_TEST_BACKEND_ROOT_VARIABLE "")
set(INFINI_RT_TEST_BACKEND_ROOT "")

if(NOT INFINI_RT_TEST_CUDATOOLKIT_ROOT AND CUDAToolkit_ROOT_DIR)
    set(INFINI_RT_TEST_CUDATOOLKIT_ROOT "${CUDAToolkit_ROOT_DIR}")
endif()

if(WITH_NVIDIA)
    set(INFINI_RT_TEST_CONSUMER_BACKEND NVIDIA)
elseif(WITH_ILUVATAR)
    set(INFINI_RT_TEST_CONSUMER_BACKEND ILUVATAR)
elseif(WITH_HYGON)
    set(INFINI_RT_TEST_CONSUMER_BACKEND HYGON)
    if(NOT INFINI_RT_TEST_CUDATOOLKIT_ROOT)
        set(INFINI_RT_TEST_CUDATOOLKIT_ROOT "${HYGON_CUDA_ROOT}")
    endif()
elseif(WITH_THEAD)
    set(INFINI_RT_TEST_CONSUMER_BACKEND THEAD)
    if(NOT INFINI_RT_TEST_CUDATOOLKIT_ROOT)
        set(INFINI_RT_TEST_CUDATOOLKIT_ROOT "${THEAD_CUDA_ROOT}")
    endif()
elseif(WITH_METAX)
    set(INFINI_RT_TEST_CONSUMER_BACKEND METAX)
    set(INFINI_RT_TEST_BACKEND_ROOT_VARIABLE InfiniRT_METAX_ROOT)
    set(INFINI_RT_TEST_BACKEND_ROOT "${MACA_PATH}")
elseif(WITH_MARS)
    set(INFINI_RT_TEST_CONSUMER_BACKEND MARS)
    set(INFINI_RT_TEST_BACKEND_ROOT_VARIABLE InfiniRT_MARS_ROOT)
    set(INFINI_RT_TEST_BACKEND_ROOT "${HPCC_PATH}")
elseif(WITH_MOORE)
    set(INFINI_RT_TEST_CONSUMER_BACKEND MOORE)
    set(INFINI_RT_TEST_BACKEND_ROOT_VARIABLE InfiniRT_MOORE_ROOT)
    set(INFINI_RT_TEST_BACKEND_ROOT "${MUSA_ROOT}")
elseif(WITH_CAMBRICON)
    set(INFINI_RT_TEST_CONSUMER_BACKEND CAMBRICON)
    set(INFINI_RT_TEST_BACKEND_ROOT_VARIABLE InfiniRT_CAMBRICON_ROOT)
    set(INFINI_RT_TEST_BACKEND_ROOT "${NEUWARE_HOME}")
elseif(WITH_ASCEND)
    set(INFINI_RT_TEST_CONSUMER_BACKEND ASCEND)
    set(INFINI_RT_TEST_BACKEND_ROOT_VARIABLE InfiniRT_ASCEND_ROOT)
    set(INFINI_RT_TEST_BACKEND_ROOT "${ASCEND_HOME}")
elseif(WITH_KUNLUN)
    set(INFINI_RT_TEST_CONSUMER_BACKEND KUNLUN)
    set(INFINI_RT_TEST_BACKEND_ROOT_VARIABLE InfiniRT_KUNLUN_ROOT)
    set(INFINI_RT_TEST_BACKEND_ROOT "${KUNLUN_HOME}")
elseif(WITH_CPU)
    set(INFINI_RT_TEST_CONSUMER_BACKEND CPU)
endif()

set(INFINI_RT_TEST_INSTALL_COMMAND
    "${CMAKE_COMMAND}" --install "${CMAKE_BINARY_DIR}"
    --prefix "${INFINI_RT_TEST_INSTALL_PREFIX}")
if(CMAKE_CONFIGURATION_TYPES)
    list(APPEND INFINI_RT_TEST_INSTALL_COMMAND --config "$<CONFIG>")
endif()
add_test(NAME test_install COMMAND ${INFINI_RT_TEST_INSTALL_COMMAND})
set_tests_properties(test_install PROPERTIES FIXTURES_SETUP infini_rt_install)

add_test(
    NAME test_install_consumer
    COMMAND "${CMAKE_COMMAND}"
            "-DINFINI_RT_INSTALL_PREFIX=${INFINI_RT_TEST_INSTALL_PREFIX}"
            "-DINFINI_RT_REQUIRED_VERSION=${PROJECT_VERSION}"
            "-DINFINI_RT_EXPECTED_BACKENDS=${INFINI_RT_TEST_EXPECTED_BACKENDS}"
            "-DINFINI_RT_CONSUMER_SOURCE_DIR=${CMAKE_CURRENT_SOURCE_DIR}/install_consumer"
            "-DINFINI_RT_CONSUMER_SOURCE=${CMAKE_CURRENT_SOURCE_DIR}/install_consumer_smoke.cc"
            "-DINFINI_RT_CONSUMER_BINARY=${INFINI_RT_TEST_CONSUMER_BINARY}"
            "-DINFINI_RT_CMAKE_GENERATOR=${CMAKE_GENERATOR}"
            "-DINFINI_RT_CMAKE_GENERATOR_PLATFORM=${CMAKE_GENERATOR_PLATFORM}"
            "-DINFINI_RT_CMAKE_GENERATOR_TOOLSET=${CMAKE_GENERATOR_TOOLSET}"
            "-DINFINI_RT_CMAKE_BUILD_TYPE=${CMAKE_BUILD_TYPE}"
            "-DINFINI_RT_BUILD_CONFIG=$<CONFIG>"
            "-DINFINI_RT_CXX_COMPILER=${CMAKE_CXX_COMPILER}"
            "-DINFINI_RT_CMAKE_TOOLCHAIN_FILE=${CMAKE_TOOLCHAIN_FILE}"
            "-DINFINI_RT_CTEST_COMMAND=${CMAKE_CTEST_COMMAND}"
            "-DINFINI_RT_CUDATOOLKIT_ROOT=${INFINI_RT_TEST_CUDATOOLKIT_ROOT}"
            "-DINFINI_RT_BACKEND_ROOT_VARIABLE=${INFINI_RT_TEST_BACKEND_ROOT_VARIABLE}"
            "-DINFINI_RT_BACKEND_ROOT=${INFINI_RT_TEST_BACKEND_ROOT}"
            "-DINFINI_RT_CONSUMER_BACKEND=${INFINI_RT_TEST_CONSUMER_BACKEND}"
            -P "${CMAKE_CURRENT_SOURCE_DIR}/compile_install_consumer.cmake")
set_tests_properties(test_install_consumer PROPERTIES
    FIXTURES_REQUIRED infini_rt_install
    SKIP_REGULAR_EXPRESSION "Installed consumer skipped")

endif()

if(INFINI_RT_BUILD_PERFORMANCE_TESTING)
    add_subdirectory(performance)
endif()
