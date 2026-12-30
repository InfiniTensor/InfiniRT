# Included from `src/CMakeLists.txt`. Management headers are private to each
# adapter and never become include paths for other Runtime sources.
include("${PROJECT_SOURCE_DIR}/cmake/TelemetryHeaderSearch.cmake")
include("${PROJECT_SOURCE_DIR}/cmake/CheckTelemetryAdapter.cmake")

if(CMAKE_SYSTEM_NAME STREQUAL "Linux")
    if(WITH_NVIDIA AND INFINI_RT_ENABLE_NVML)
        find_path(INFINI_RT_NVML_INCLUDE_DIR nvml.h HINTS ${CUDAToolkit_INCLUDE_DIRS})
        infinirt_find_header_recursive(INFINI_RT_NVML_INCLUDE_DIR
            NAMES nvml.h ROOTS ${CUDAToolkit_INCLUDE_DIRS})
        if(EXISTS "${INFINI_RT_NVML_INCLUDE_DIR}/nvml.h")
            infinirt_add_telemetry_adapter(nvidia NVML
                HEADERS "${INFINI_RT_NVML_INCLUDE_DIR}" RUNTIME ${CUDAToolkit_INCLUDE_DIRS})
        else()
            message(STATUS "InfiniRT telemetry: NVML headers missing, adapter disabled")
        endif()
    elseif(WITH_CAMBRICON)
        find_path(INFINI_RT_CNDEV_INCLUDE_DIR cndev.h
            HINTS "${NEUWARE_HOME}/include" /usr/local/neuware/include)
        infinirt_find_header_recursive(INFINI_RT_CNDEV_INCLUDE_DIR
            NAMES cndev.h ROOTS "${NEUWARE_HOME}/include" /usr/local/neuware/include)
        if(INFINI_RT_CNDEV_INCLUDE_DIR)
            infinirt_add_telemetry_adapter(cambricon CNDEV
                HEADERS "${INFINI_RT_CNDEV_INCLUDE_DIR}" RUNTIME "${NEUWARE_HOME}/include"
                FEATURES NAME MEMORY UTIL POWER TEMP CLOCK LINK MIM SMLU)
        endif()
    elseif(WITH_ASCEND)
        set(_dcmi_roots "${ASCEND_ROOT}/driver/include" "${ASCEND_HOME}/include" /usr/local/dcmi)
        find_path(INFINI_RT_DCMI_INCLUDE_DIR dcmi_interface_api.h HINTS ${_dcmi_roots})
        infinirt_find_header_recursive(INFINI_RT_DCMI_INCLUDE_DIR
            NAMES dcmi_interface_api.h ROOTS ${_dcmi_roots})
        if(INFINI_RT_DCMI_INCLUDE_DIR)
            if(INFINI_RT_ASCEND_HBM_BW)
                set(_dcmi_bandwidth HBM_BW)
            else()
                set(_dcmi_bandwidth)
            endif()
            infinirt_add_telemetry_adapter(ascend DCMI ENABLE ASCEND_DCMI
                HEADERS "${INFINI_RT_DCMI_INCLUDE_DIR}" RUNTIME ${INFINI_RT_ASCEND_INCLUDE_DIRS}
                FEATURES UTILIZATION FREQUENCY HBM HBM_CAPACITY CHIP_INFO PCIE_INFO ${_dcmi_bandwidth})
        endif()
    elseif(WITH_METAX)
        set(_mx_roots "${MACA_PATH}/include" /opt/mxdriver/include)
        find_path(INFINI_RT_MXSML_INCLUDE_DIR MxSml.h HINTS ${_mx_roots} PATH_SUFFIXES mxsml)
        find_path(INFINI_RT_MXSML_EX_INCLUDE_DIR MxSmlExtension.h HINTS ${_mx_roots} PATH_SUFFIXES mxsml)
        infinirt_find_header_recursive(INFINI_RT_MXSML_INCLUDE_DIR
            NAMES MxSml.h ROOTS ${_mx_roots})
        infinirt_find_header_recursive(INFINI_RT_MXSML_EX_INCLUDE_DIR
            NAMES MxSmlExtension.h ROOTS ${_mx_roots})
        if(INFINI_RT_MXSML_INCLUDE_DIR AND INFINI_RT_MXSML_EX_INCLUDE_DIR)
            infinirt_add_telemetry_adapter(metax MXSML
                HEADERS "${INFINI_RT_MXSML_INCLUDE_DIR}" "${INFINI_RT_MXSML_EX_INCLUDE_DIR}"
                RUNTIME "${MACA_PATH}/include" FEATURES UTILIZATION PCIE_THROUGHPUT)
        endif()
    elseif(WITH_MOORE)
        find_path(INFINI_RT_MTML_INCLUDE_DIR NAMES mtml.h mtml_2.2.0.h
            HINTS "${MUSA_ROOT}/include" "${MUSA_ROOT}/include/mtml")
        infinirt_find_header_recursive(INFINI_RT_MTML_INCLUDE_DIR
            NAMES mtml.h mtml_2.2.0.h ROOTS "${MUSA_ROOT}/include")
        if(INFINI_RT_MTML_INCLUDE_DIR)
            infinirt_add_telemetry_adapter(moore MTML
                HEADERS "${INFINI_RT_MTML_INCLUDE_DIR}" RUNTIME "${MUSA_ROOT}/include"
                FEATURES UTILIZATION)
        endif()
    elseif(WITH_ILUVATAR)
        # An SDK using the generic `api.h` name needs an explicit include path.
        find_path(INFINI_RT_IXML_INCLUDE_DIR ixml.h HINTS ${CUDAToolkit_INCLUDE_DIRS})
        infinirt_find_header_recursive(INFINI_RT_IXML_INCLUDE_DIR
            NAMES ixml.h ROOTS ${CUDAToolkit_INCLUDE_DIRS})
        if(INFINI_RT_IXML_INCLUDE_DIR)
            infinirt_add_telemetry_adapter(iluvatar IXML
                HEADERS "${INFINI_RT_IXML_INCLUDE_DIR}" RUNTIME ${CUDAToolkit_INCLUDE_DIRS}
                FEATURES UTILIZATION PCIE_THROUGHPUT)
        endif()
    elseif(WITH_HYGON)
        set(_rsmi_roots "${DTK_ROOT}" "$ENV{DTK_ROOT}" /opt/hyhal)
        find_path(INFINI_RT_RSMI_INCLUDE_DIR rocm_smi.h HINTS ${_rsmi_roots}
            PATH_SUFFIXES include/rocm_smi include rocm_smi/include)
        infinirt_find_header_recursive(INFINI_RT_RSMI_INCLUDE_DIR
            NAMES rocm_smi.h ROOTS ${_rsmi_roots})
        if(INFINI_RT_RSMI_INCLUDE_DIR)
            get_filename_component(_rsmi_parent "${INFINI_RT_RSMI_INCLUDE_DIR}" DIRECTORY)
            infinirt_add_telemetry_adapter(hygon RSMI ENABLE HYGON_RSMI
                HEADERS "${INFINI_RT_RSMI_INCLUDE_DIR}" "${_rsmi_parent}"
                RUNTIME ${CUDAToolkit_INCLUDE_DIRS}
                FEATURES NAME MEMORY_TOTAL MEMORY_USAGE COMPUTE MEMORY_BUSY CLOCK
                         POWER POWER_GET POWER_CAP TEMPERATURE PCIE)
        endif()
    endif()
endif()
