# Optional, private telemetry backends. Included from src/CMakeLists.txt so
# capability checks remain visible to the test directory.
include("${PROJECT_SOURCE_DIR}/cmake/TelemetryHeaderSearch.cmake")

if(WITH_CAMBRICON AND CMAKE_SYSTEM_NAME STREQUAL "Linux")
    find_path(INFINI_RT_CNDEV_INCLUDE_DIR cndev.h HINTS "${NEUWARE_HOME}/include" /usr/local/neuware/include)
    infinirt_find_header_recursive(INFINI_RT_CNDEV_INCLUDE_DIR
        NAMES cndev.h ROOTS "${NEUWARE_HOME}/include" /usr/local/neuware/include)
    if(INFINI_RT_CNDEV_INCLUDE_DIR)
        include(CheckCXXSourceCompiles)
        set(_infinirt_saved_required_includes "${CMAKE_REQUIRED_INCLUDES}")
        set(CMAKE_REQUIRED_INCLUDES "${INFINI_RT_CNDEV_INCLUDE_DIR};${NEUWARE_HOME}/include")
        unset(INFINI_RT_CNDEV_SDK_COMPATIBLE CACHE)
        check_cxx_source_compiles("#include <cnrt.h>
#include <cndev.h>
int main() {
  cnrtDeviceProp_t p{}; (void)p.uuid.uuid[0];
  cndevUUID_t u{}; (void)u.version; (void)u.uuid[0];
  cndevPCIeInfoV2_t b{}; (void)b.domain; (void)b.bus; (void)b.device; (void)b.function;
  using A=decltype(&cnrtGetDeviceCount); using B=decltype(&cnrtGetDeviceProperties);
  using C=decltype(&cnrtDeviceGetPCIBusId); using D=decltype(&cndevInit);
  using E=decltype(&cndevGetDeviceHandleByPciBusId); using F=decltype(&cndevGetPCIeInfoV2);
  using G=decltype(&cndevGetUUID); cndevDevice_t device{}; cndevRet_t status=CNDEV_SUCCESS;
  return sizeof(A)+sizeof(B)+sizeof(C)+sizeof(D)+sizeof(E)+sizeof(F)+sizeof(G)
      + device + status + CNDEV_ERROR_NOT_SUPPORTED + CNDEV_ERROR_NO_PERMISSION
      + CNDEV_VERSION_1 + cnrtSuccess == 0;
}" INFINI_RT_CNDEV_SDK_COMPATIBLE)
        if(INFINI_RT_CNDEV_SDK_COMPATIBLE)
            foreach(_feature NAME MEMORY UTIL POWER TEMP CLOCK LINK MIM SMLU)
                if(_feature STREQUAL "NAME")
                    set(_probe "using F=decltype(&cndevGetCardNameStringByDevId); return sizeof(F)==0;")
                elseif(_feature STREQUAL "MEMORY")
                    set(_probe "cndevMemoryInfoV2_t x{}; using F=decltype(&cndevGetMemoryUsageV2); return sizeof(F)+x.physicalMemoryTotal+x.physicalMemoryUsed==0;")
                elseif(_feature STREQUAL "UTIL")
                    set(_probe "cndevUtilizationInfo_t x{}; using F=decltype(&cndevGetDeviceUtilizationInfo); return sizeof(F)+x.version+x.averageCoreUtilization==0;")
                elseif(_feature STREQUAL "POWER")
                    set(_probe "cndevDevicePowerInfo_t x{}; using F=decltype(&cndevGetDevicePowerInfo); return sizeof(F)+x.usage+x.cap==0;")
                elseif(_feature STREQUAL "TEMP")
                    set(_probe "cndevTemperatureInfo_t x{}; using F=decltype(&cndevGetTemperatureInfo); return sizeof(F)+x.version+x.chip==0;")
                elseif(_feature STREQUAL "CLOCK")
                    set(_probe "cndevFrequencyInfo_t x{}; using F=decltype(&cndevGetFrequencyInfo); return sizeof(F)+x.version+x.boardFreq==0;")
                elseif(_feature STREQUAL "LINK")
                    set(_probe "cndevCurrentPCIInfo_t x{}; using F=decltype(&cndevGetCurrentPCIInfo); return sizeof(F)+x.version+x.currentSpeed+x.currentWidth==0;")
                elseif(_feature STREQUAL "MIM")
                    set(_probe "cndevMimMode_t x{}; using F=decltype(&cndevGetMimMode); return sizeof(F)+x.version+x.mimMode+CNDEV_FEATURE_DISABLED==0;")
                else()
                    set(_probe "cndevSMLUMode_t x{}; using F=decltype(&cndevGetSMLUMode); return sizeof(F)+x.version+x.smluMode+CNDEV_FEATURE_DISABLED==0;")
                endif()
                unset(INFINI_RT_CNDEV_HAS_${_feature} CACHE)
                check_cxx_source_compiles("#include <cndev.h>\nint main() { ${_probe} }" INFINI_RT_CNDEV_HAS_${_feature})
                if(INFINI_RT_CNDEV_HAS_${_feature})
                    target_compile_definitions(infinirt PRIVATE INFINI_RT_CNDEV_HAS_${_feature}=1)
                endif()
            endforeach()
            target_sources(infinirt PRIVATE telemetry/cambricon.cc)
            target_include_directories(infinirt PRIVATE "${INFINI_RT_CNDEV_INCLUDE_DIR}")
            target_compile_definitions(infinirt PRIVATE INFINI_RT_HAS_CNDEV=1)
            target_link_libraries(infinirt PRIVATE ${CMAKE_DL_LIBS})
            message(STATUS "InfiniRT telemetry: Cambricon CNDev adapter enabled")
        else()
            message(STATUS "InfiniRT telemetry: CNDev mapping declarations unavailable")
        endif()
        set(CMAKE_REQUIRED_INCLUDES "${_infinirt_saved_required_includes}")
    else()
        message(STATUS "InfiniRT telemetry: CNDev headers not found; Cambricon adapter unavailable")
    endif()
endif()

# T-Head HGML is optional. Use its SDK declarations rather than reconstructing
# the ABI: in particular, hgmlDevice_t and PCI structures differ from NVML.
if(WITH_THEAD AND CMAKE_SYSTEM_NAME STREQUAL "Linux")
    option(INFINI_RT_THEAD_ASSUME_WHOLE
        "Assume T-Head Runtime devices are whole physical devices" ON)
    set(_infinirt_hgml_roots "${THEAD_CUDA_ROOT}/include" ${CUDAToolkit_INCLUDE_DIRS}
        /usr/local/PPU_SDK/include)
    if(DEFINED ENV{PPU_SDK_ROOT} AND NOT "$ENV{PPU_SDK_ROOT}" STREQUAL "")
        list(APPEND _infinirt_hgml_roots "$ENV{PPU_SDK_ROOT}/include" "$ENV{PPU_SDK_ROOT}/targets")
    endif()
    list(APPEND _infinirt_hgml_roots /usr/local/PPU_SDK/targets)
    find_path(INFINI_RT_HGML_INCLUDE_DIR hgml.h HINTS ${_infinirt_hgml_roots})
    infinirt_find_header_recursive(INFINI_RT_HGML_INCLUDE_DIR NAMES hgml.h
        ROOTS ${_infinirt_hgml_roots})
    if(INFINI_RT_HGML_INCLUDE_DIR)
        include(CheckCXXSourceCompiles)
        set(_infinirt_saved_required_includes "${CMAKE_REQUIRED_INCLUDES}")
        set(CMAKE_REQUIRED_INCLUDES "${INFINI_RT_HGML_INCLUDE_DIR};${CUDAToolkit_INCLUDE_DIRS}")
        unset(INFINI_RT_HGML_SDK_COMPATIBLE CACHE)
        check_cxx_source_compiles("#include <cuda_runtime_api.h>
#include <hgml.h>
#include <type_traits>
int main() { hgmlDevice_t d{}; hgmlPciInfo_t p{}; (void)d; (void)p.busId[0];
static_assert(std::is_array<decltype(p.busId)>::value);
unsigned n{}; using A=decltype(hgmlInit()); using B=decltype(hgmlDeviceGetCount(&n));
using C=decltype(hgmlDeviceGetHandleByIndex(n,&d)); using D=decltype(hgmlDeviceGetPciInfo(d,&p));
return sizeof(A)+sizeof(B)+sizeof(C)+sizeof(D)+HGML_SUCCESS==0; }" INFINI_RT_HGML_SDK_COMPATIBLE)
        if(INFINI_RT_HGML_SDK_COMPATIBLE)
            foreach(_feature NAME MEMORY UTILIZATION CLOCK POWER TEMPERATURE)
                if(_feature STREQUAL "NAME")
                    set(_probe "hgmlDevice_t d{}; char b[8]{}; using F=decltype(hgmlDeviceGetName(d,b,8)); return sizeof(F)==0;")
                elseif(_feature STREQUAL "MEMORY")
                    set(_probe "hgmlDevice_t d{}; hgmlMemory_t m{}; using F=decltype(hgmlDeviceGetMemoryInfo(d,&m)); return sizeof(F)+m.total+m.free==0;")
                elseif(_feature STREQUAL "UTILIZATION")
                    set(_probe "hgmlDevice_t d{}; hgmlUtilization_t u{}; using F=decltype(hgmlDeviceGetUtilizationRates(d,&u)); return sizeof(F)+u.gpu+u.memory==0;")
                elseif(_feature STREQUAL "CLOCK")
                    set(_probe "hgmlDevice_t d{}; unsigned n{}; using F=decltype(hgmlDeviceGetClockInfo(d,HGML_CLOCK_SM,&n)); return sizeof(F)+HGML_CLOCK_MEM==0;")
                elseif(_feature STREQUAL "POWER")
                    set(_probe "hgmlDevice_t d{}; unsigned n{}; using F=decltype(hgmlDeviceGetPowerUsage(d,&n)); return sizeof(F)==0;")
                else()
                    set(_probe "hgmlDevice_t d{}; unsigned n{}; using F=decltype(hgmlDeviceGetTemperature(d,HGML_TEMPERATURE_GPU,&n)); return sizeof(F)==0;")
                endif()
                unset(INFINI_RT_HGML_HAS_${_feature} CACHE)
                check_cxx_source_compiles("#include <hgml.h>\nint main() { ${_probe} }" INFINI_RT_HGML_HAS_${_feature})
                if(INFINI_RT_HGML_HAS_${_feature})
                    target_compile_definitions(infinirt PRIVATE INFINI_RT_HGML_HAS_${_feature}=1)
                endif()
            endforeach()
            foreach(_error NOT_SUPPORTED NO_PERMISSION)
                unset(INFINI_RT_HGML_HAS_ERROR_${_error} CACHE)
                check_cxx_source_compiles("#include <hgml.h>\nint main() { return HGML_ERROR_${_error}; }" INFINI_RT_HGML_HAS_ERROR_${_error})
                if(INFINI_RT_HGML_HAS_ERROR_${_error})
                    target_compile_definitions(infinirt PRIVATE INFINI_RT_HGML_HAS_ERROR_${_error}=1)
                endif()
            endforeach()
            target_sources(infinirt PRIVATE telemetry/thead.cc)
            target_include_directories(infinirt BEFORE PRIVATE "${INFINI_RT_HGML_INCLUDE_DIR}")
            target_compile_definitions(infinirt PRIVATE INFINI_RT_HAS_THEAD_HGML=1)
            if(INFINI_RT_THEAD_ASSUME_WHOLE)
                target_compile_definitions(infinirt PRIVATE INFINI_RT_THEAD_ASSUME_WHOLE=1)
            endif()
            target_link_libraries(infinirt PRIVATE ${CMAKE_DL_LIBS})
            message(STATUS "InfiniRT telemetry: T-Head HGML adapter enabled (not hardware verified); whole-device assertion: ${INFINI_RT_THEAD_ASSUME_WHOLE}")
        else()
            message(STATUS "InfiniRT telemetry: HGML mapping declarations unavailable")
        endif()
        set(CMAKE_REQUIRED_INCLUDES "${_infinirt_saved_required_includes}")
    else()
        message(STATUS "InfiniRT telemetry: hgml.h not found; T-Head adapter unavailable")
    endif()
endif()

if(WITH_HYGON AND CMAKE_SYSTEM_NAME STREQUAL "Linux")
    option(INFINI_RT_HYGON_ASSUME_WHOLE
        "Assume Hygon Runtime devices are whole physical devices" ON)
    find_path(INFINI_RT_RSMI_INCLUDE_DIR rocm_smi.h
        HINTS "${DTK_ROOT}" "$ENV{DTK_ROOT}" /opt/hyhal
        PATH_SUFFIXES include/rocm_smi include rocm_smi/include)
    infinirt_find_header_recursive(INFINI_RT_RSMI_INCLUDE_DIR
        NAMES rocm_smi.h ROOTS "${DTK_ROOT}" "$ENV{DTK_ROOT}" /opt/hyhal)
    if(INFINI_RT_RSMI_INCLUDE_DIR)
        # DTK's rocm_smi.h includes <rocm_smi/kfd_ioctl.h>, so it also
        # needs the parent of the directory containing the main header.
        get_filename_component(_infinirt_rsmi_include_root "${INFINI_RT_RSMI_INCLUDE_DIR}" DIRECTORY)
        include(CheckCXXSourceCompiles)
        set(_infinirt_saved_required_includes "${CMAKE_REQUIRED_INCLUDES}")
        set(CMAKE_REQUIRED_INCLUDES "${INFINI_RT_RSMI_INCLUDE_DIR};${_infinirt_rsmi_include_root}")
        unset(INFINI_RT_RSMI_SDK_COMPATIBLE CACHE)
        check_cxx_source_compiles("#include <rocm_smi.h>
int main() { using A=decltype(&rsmi_init); using B=decltype(&rsmi_num_monitor_devices); using C=decltype(&rsmi_dev_pci_id_get); auto a=RSMI_STATUS_SUCCESS; auto b=RSMI_STATUS_NOT_SUPPORTED; auto c=RSMI_STATUS_NOT_YET_IMPLEMENTED; auto d=RSMI_STATUS_PERMISSION; return sizeof(A)+sizeof(B)+sizeof(C)+a+b+c+d==0; }" INFINI_RT_RSMI_SDK_COMPATIBLE)
        if(INFINI_RT_RSMI_SDK_COMPATIBLE)
            foreach(_feature NAME MEMORY_TOTAL MEMORY_USAGE COMPUTE MEMORY_BUSY CLOCK POWER POWER_GET POWER_CAP TEMPERATURE PCIE)
                if(_feature STREQUAL "NAME")
                    set(_probe "using F=decltype(&rsmi_dev_name_get); return sizeof(F)==0;")
                elseif(_feature STREQUAL "MEMORY_TOTAL")
                    set(_probe "using F=decltype(&rsmi_dev_memory_total_get); auto t=RSMI_MEM_TYPE_VRAM; return sizeof(F)+t==0;")
                elseif(_feature STREQUAL "MEMORY_USAGE")
                    set(_probe "using F=decltype(&rsmi_dev_memory_usage_get); auto t=RSMI_MEM_TYPE_VRAM; return sizeof(F)+t==0;")
                elseif(_feature STREQUAL "COMPUTE")
                    set(_probe "using F=decltype(&rsmi_dev_busy_percent_get); return sizeof(F)==0;")
                elseif(_feature STREQUAL "MEMORY_BUSY")
                    set(_probe "using F=decltype(&rsmi_dev_memory_busy_percent_get); return sizeof(F)==0;")
                elseif(_feature STREQUAL "CLOCK")
                    set(_probe "using F=decltype(&rsmi_dev_gpu_clk_freq_get); rsmi_frequencies_t f{}; return sizeof(F)+f.current+f.num_supported+f.frequency[0]+RSMI_CLK_TYPE_SYS+RSMI_CLK_TYPE_MEM+RSMI_MAX_NUM_FREQUENCIES==0;")
                elseif(_feature STREQUAL "POWER")
                    set(_probe "using F=decltype(&rsmi_dev_power_ave_get); return sizeof(F)==0;")
                elseif(_feature STREQUAL "POWER_GET")
                    set(_probe "uint64_t p{}; RSMI_POWER_TYPE t=RSMI_INVALID_POWER; using F=decltype(rsmi_dev_power_get(0,&p,&t)); return sizeof(F)+RSMI_AVERAGE_POWER+RSMI_CURRENT_POWER==0;")
                elseif(_feature STREQUAL "POWER_CAP")
                    set(_probe "using F=decltype(&rsmi_dev_power_cap_get); return sizeof(F)==0;")
                elseif(_feature STREQUAL "TEMPERATURE")
                    set(_probe "using F=decltype(&rsmi_dev_temp_metric_get); return sizeof(F)+RSMI_TEMP_TYPE_EDGE+RSMI_TEMP_CURRENT==0;")
                else()
                    set(_probe "using F=decltype(&rsmi_dev_pci_bandwidth_get); rsmi_pcie_bandwidth_t p{}; return sizeof(F)+p.transfer_rate.current+p.transfer_rate.num_supported+p.transfer_rate.frequency[0]+p.lanes[0]+RSMI_MAX_NUM_FREQUENCIES==0;")
                endif()
                unset(INFINI_RT_RSMI_HAS_${_feature} CACHE)
                check_cxx_source_compiles("#include <rocm_smi.h>\nint main() { ${_probe} }" INFINI_RT_RSMI_HAS_${_feature})
                if(INFINI_RT_RSMI_HAS_${_feature})
                    target_compile_definitions(infinirt PRIVATE INFINI_RT_RSMI_HAS_${_feature}=1)
                endif()
            endforeach()
            target_sources(infinirt PRIVATE telemetry/hygon.cc)
            target_include_directories(infinirt PRIVATE "${INFINI_RT_RSMI_INCLUDE_DIR}" "${_infinirt_rsmi_include_root}")
            target_compile_definitions(infinirt PRIVATE INFINI_RT_HAS_HYGON_RSMI=1)
            if(INFINI_RT_HYGON_ASSUME_WHOLE)
                target_compile_definitions(infinirt PRIVATE INFINI_RT_HYGON_ASSUME_WHOLE=1)
            endif()
            target_link_libraries(infinirt PRIVATE ${CMAKE_DL_LIBS})
            message(STATUS "InfiniRT telemetry: Hygon RSMI adapter enabled; whole-device assertion: ${INFINI_RT_HYGON_ASSUME_WHOLE}")
        else()
            message(STATUS "InfiniRT telemetry: RSMI mapping declarations unavailable")
        endif()
        set(CMAKE_REQUIRED_INCLUDES "${_infinirt_saved_required_includes}")
    else()
        message(STATUS "InfiniRT telemetry: RSMI headers not found; Hygon adapter unavailable")
    endif()
endif()

# NVML is an optional, private runtime-loaded dependency. Its headers are
# needed only to compile the NVIDIA adapter; no NVML library is linked.
if(WITH_NVIDIA AND INFINI_RT_ENABLE_NVML AND CMAKE_SYSTEM_NAME STREQUAL "Linux")
    find_path(INFINI_RT_NVML_INCLUDE_DIR nvml.h
        HINTS ${CUDAToolkit_INCLUDE_DIRS})
    infinirt_find_header_recursive(INFINI_RT_NVML_INCLUDE_DIR
        NAMES nvml.h ROOTS ${CUDAToolkit_INCLUDE_DIRS})
    if(INFINI_RT_NVML_INCLUDE_DIR)
        target_sources(infinirt PRIVATE telemetry/nvidia.cc)
        target_include_directories(infinirt PRIVATE ${INFINI_RT_NVML_INCLUDE_DIR})
        target_compile_definitions(infinirt PRIVATE INFINI_RT_HAS_NVML=1)
        target_link_libraries(infinirt PRIVATE ${CMAKE_DL_LIBS})
        message(STATUS "InfiniRT telemetry: NVML adapter enabled")
    else()
        message(STATUS "InfiniRT telemetry: nvml.h not found; NVIDIA telemetry unavailable")
    endif()
endif()

if(WITH_ILUVATAR)
    if(CMAKE_SYSTEM_NAME STREQUAL "Linux")
        # A compatible api.h can be supplied explicitly. Do not search for
        # this generic filename implicitly. The adapter requires native IXML
        # names; an NVML-only compatibility header is insufficient.
        find_path(INFINI_RT_IXML_INCLUDE_DIR NAMES ixml.h
            HINTS ${CUDAToolkit_INCLUDE_DIRS})
        infinirt_find_header_recursive(INFINI_RT_IXML_INCLUDE_DIR
            NAMES ixml.h ROOTS ${CUDAToolkit_INCLUDE_DIRS})
        if(INFINI_RT_IXML_INCLUDE_DIR)
            include(CheckCXXSourceCompiles)
            set(_infinirt_saved_required_includes "${CMAKE_REQUIRED_INCLUDES}")
            set(CMAKE_REQUIRED_INCLUDES "${CUDAToolkit_INCLUDE_DIRS};${INFINI_RT_IXML_INCLUDE_DIR}")
            unset(INFINI_RT_IXML_SDK_COMPATIBLE CACHE)
            check_cxx_source_compiles("#include <cuda_runtime_api.h>
#if __has_include(<ixml.h>)
#include <ixml.h>
#else
#include <api.h>
#endif
int main() { cudaDeviceProp p{}; (void)p.uuid.bytes[0]; ixmlMemory_t m{}; (void)m.total; (void)m.free;
using A=decltype(&ixmlInit_v2); using B=decltype(&ixmlDeviceGetHandleByPciBusId_v2);
using C=decltype(&ixmlDeviceGetMemoryInfo); using D=decltype(&ixmlDeviceGetUUID);
using E=decltype(&ixmlDeviceGetName); using F=decltype(&ixmlDeviceGetPowerUsage);
using G=decltype(&ixmlDeviceGetTemperature); using H=decltype(&ixmlDeviceGetClockInfo);
using I=decltype(&ixmlDeviceGetCurrPcieLinkGeneration); using J=decltype(&ixmlDeviceGetCurrPcieLinkWidth);
return sizeof(A)+sizeof(B)+sizeof(C)+sizeof(D)+sizeof(E)+sizeof(F)+sizeof(G)+sizeof(H)+sizeof(I)+sizeof(J)
  + IXML_SUCCESS + IXML_ERROR_NOT_SUPPORTED + IXML_ERROR_FUNCTION_NOT_FOUND + IXML_ERROR_NO_PERMISSION
  + IXML_ERROR_LIBRARY_NOT_FOUND + IXML_TEMPERATURE_GPU + IXML_CLOCK_SM + IXML_CLOCK_MEM == 0; }" INFINI_RT_IXML_SDK_COMPATIBLE)
            unset(INFINI_RT_IXML_HAS_UTILIZATION CACHE)
            check_cxx_source_compiles("#if __has_include(<ixml.h>)
#include <ixml.h>
#else
#include <api.h>
#endif
int main() { ixmlUtilization_t u{}; (void)u.gpu; (void)u.memory; using F=decltype(&ixmlDeviceGetUtilizationRates); return sizeof(F)==0; }" INFINI_RT_IXML_HAS_UTILIZATION)
            unset(INFINI_RT_IXML_HAS_PCIE_THROUGHPUT CACHE)
            check_cxx_source_compiles("#if __has_include(<ixml.h>)
#include <ixml.h>
#else
#include <api.h>
#endif
int main() { using F=decltype(&ixmlDeviceGetPcieThroughput); auto a=IXML_PCIE_UTIL_TX_BYTES; auto b=IXML_PCIE_UTIL_RX_BYTES; return sizeof(F)+a+b==0; }" INFINI_RT_IXML_HAS_PCIE_THROUGHPUT)
            set(CMAKE_REQUIRED_INCLUDES "${_infinirt_saved_required_includes}")
            if(INFINI_RT_IXML_SDK_COMPATIBLE)
                target_sources(infinirt PRIVATE telemetry/iluvatar.cc)
                target_include_directories(infinirt PRIVATE "${INFINI_RT_IXML_INCLUDE_DIR}")
                target_compile_definitions(infinirt PRIVATE INFINI_RT_HAS_IXML=1)
                if(INFINI_RT_IXML_HAS_UTILIZATION)
                    target_compile_definitions(infinirt PRIVATE INFINI_RT_IXML_HAS_UTILIZATION=1)
                endif()
                if(INFINI_RT_IXML_HAS_PCIE_THROUGHPUT)
                    target_compile_definitions(infinirt PRIVATE INFINI_RT_IXML_HAS_PCIE_THROUGHPUT=1)
                endif()
                if(INFINI_RT_IXML_ASSUME_WHOLE)
                    target_compile_definitions(infinirt PRIVATE INFINI_RT_IXML_ASSUME_WHOLE=1)
                endif()
                target_link_libraries(infinirt PRIVATE ${CMAKE_DL_LIBS})
                message(STATUS "InfiniRT telemetry: IXML adapter enabled")
                if(NOT INFINI_RT_IXML_ASSUME_WHOLE)
                    message(STATUS "InfiniRT telemetry: IXML queries fail closed until whole-device scope is confirmed")
                endif()
            else()
                message(STATUS "InfiniRT telemetry: IXML/CoreX declarations incomplete")
            endif()
        endif()
    endif()
endif()

if(WITH_METAX)
    if(CMAKE_SYSTEM_NAME STREQUAL "Linux")
        find_path(INFINI_RT_MXSML_INCLUDE_DIR MxSml.h
            HINTS "${MACA_PATH}/include" "/opt/mxdriver/include"
            PATH_SUFFIXES mxsml)
        find_path(INFINI_RT_MXSML_EX_INCLUDE_DIR MxSmlExtension.h
            HINTS "${MACA_PATH}/include" "/opt/mxdriver/include"
            PATH_SUFFIXES mxsml)
        set(_infinirt_mxsml_roots "/opt/mxdriver/include")
        if(MACA_PATH)
            list(PREPEND _infinirt_mxsml_roots "${MACA_PATH}/include")
        endif()
        infinirt_find_header_recursive(INFINI_RT_MXSML_INCLUDE_DIR
            NAMES MxSml.h ROOTS ${_infinirt_mxsml_roots})
        infinirt_find_header_recursive(INFINI_RT_MXSML_EX_INCLUDE_DIR
            NAMES MxSmlExtension.h ROOTS ${_infinirt_mxsml_roots})
        if(INFINI_RT_MXSML_INCLUDE_DIR AND INFINI_RT_MXSML_EX_INCLUDE_DIR)
            include(CheckCXXSourceCompiles)
            set(_infinirt_saved_required_includes "${CMAKE_REQUIRED_INCLUDES}")
            set(CMAKE_REQUIRED_INCLUDES "${MACA_PATH}/include;${INFINI_RT_MXSML_INCLUDE_DIR};${INFINI_RT_MXSML_EX_INCLUDE_DIR}")
            unset(INFINI_RT_MXSML_SDK_COMPATIBLE CACHE)
            check_cxx_source_compiles("#include <mcr/mc_runtime.h>
#include <MxSml.h>
#include <MxSmlExtension.h>
int main() { mcDeviceProp_t p{}; (void)p.uuid.bytes[0]; mxSmlDeviceInfo_t info{}; (void)info.mode; mxsmlExMemory_t mem{}; (void)mem.free;
using A=decltype(&mcGetDeviceProperties); using B=decltype(&mxSmlInit); using C=decltype(&mxSmlGetDeviceCount); using D=decltype(&mxSmlGetDeviceInfo); using P=decltype(&mxSmlGetPcieInfo);
using E=decltype(&mxSmlExInit); using F=decltype(&mxSmlExDeviceGetHandleByUUID); using G=decltype(&mxSmlExDeviceGetUUID); using H=decltype(&mxSmlExDeviceGetMemoryInfo);
using I=decltype(&mxSmlExDeviceGetName); using J=decltype(&mxSmlExGetPowerUsage); using K=decltype(&mxSmlExDeviceGetTemperature);
using L=decltype(&mxSmlExDeviceGetClockInfo);
return sizeof(A)+sizeof(B)+sizeof(C)+sizeof(D)+sizeof(E)+sizeof(F)+sizeof(G)+sizeof(H)+sizeof(I)+sizeof(J)+sizeof(K)+sizeof(L)+sizeof(P)==0; }" INFINI_RT_MXSML_SDK_COMPATIBLE)
            unset(INFINI_RT_MXSML_HAS_UTILIZATION CACHE)
            check_cxx_source_compiles("#include <MxSmlExtension.h>
int main() { mxsmlExUtilization_t u{}; (void)u.gpu; using F=decltype(&mxSmlExDeviceGetUtilization); return sizeof(F)==0; }" INFINI_RT_MXSML_HAS_UTILIZATION)
            unset(INFINI_RT_MXSML_HAS_PCIE_THROUGHPUT CACHE)
            check_cxx_source_compiles("#include <MxSmlExtension.h>
int main() { using F=decltype(&mxSmlExGetPcieThroughput); auto a=MXSMLEX_PCIE_UTIL_TX_BYTES; auto b=MXSMLEX_PCIE_UTIL_RX_BYTES; return sizeof(F)+a+b==0; }" INFINI_RT_MXSML_HAS_PCIE_THROUGHPUT)
            set(CMAKE_REQUIRED_INCLUDES "${_infinirt_saved_required_includes}")
            if(INFINI_RT_MXSML_SDK_COMPATIBLE)
                target_sources(infinirt PRIVATE telemetry/metax.cc)
                target_include_directories(infinirt PRIVATE "${INFINI_RT_MXSML_INCLUDE_DIR}" "${INFINI_RT_MXSML_EX_INCLUDE_DIR}")
                target_compile_definitions(infinirt PRIVATE INFINI_RT_HAS_MXSML=1)
                if(INFINI_RT_MXSML_HAS_UTILIZATION)
                    target_compile_definitions(infinirt PRIVATE INFINI_RT_MXSML_HAS_UTILIZATION=1)
                endif()
                if(INFINI_RT_MXSML_HAS_PCIE_THROUGHPUT)
                    target_compile_definitions(infinirt PRIVATE INFINI_RT_MXSML_HAS_PCIE_THROUGHPUT=1)
                endif()
                target_link_libraries(infinirt PRIVATE ${CMAKE_DL_LIBS})
                message(STATUS "InfiniRT telemetry: MXSML adapter enabled")
            else()
                message(STATUS "InfiniRT telemetry: MACA/MXSML declarations incomplete")
            endif()
        endif()
    endif()
endif()

if(WITH_MOORE)
    if(CMAKE_SYSTEM_NAME STREQUAL "Linux")
        find_path(INFINI_RT_MTML_INCLUDE_DIR NAMES mtml.h mtml_2.2.0.h
            HINTS "${MUSA_ROOT}/include" "${MUSA_ROOT}/include/mtml")
        infinirt_find_header_recursive(INFINI_RT_MTML_INCLUDE_DIR
            NAMES mtml.h mtml_2.2.0.h ROOTS "${MUSA_ROOT}/include")
        if(INFINI_RT_MTML_INCLUDE_DIR)
            include(CheckCXXSourceCompiles)
            set(_infinirt_saved_required_includes "${CMAKE_REQUIRED_INCLUDES}")
            set(CMAKE_REQUIRED_INCLUDES "${MUSA_ROOT}/include;${INFINI_RT_MTML_INCLUDE_DIR}")
            unset(INFINI_RT_MTML_SDK_COMPATIBLE CACHE)
            check_cxx_source_compiles("#include <musa_runtime.h>
#if __has_include(<mtml.h>)
#include <mtml.h>
#else
#include <mtml_2.2.0.h>
#endif
int main() { musaDeviceProp u{}; (void)u.uuid.bytes[0]; MtmlPciInfo p{}; (void)p.pciCurGen;
using A=decltype(&musaGetDeviceProperties); using B=decltype(&musaDeviceGetPCIBusId); using C=decltype(&mtmlLibraryInit);
using D=decltype(&mtmlLibraryInitDeviceByUuid); using E=decltype(&mtmlDeviceGetUUID); using F=decltype(&mtmlDeviceGetPciInfo);
using G=decltype(&mtmlDeviceGetName); using H=decltype(&mtmlDeviceGetPowerUsage); using I=decltype(&mtmlDeviceInitGpu);
using J=decltype(&mtmlGpuGetTemperature); using K=decltype(&mtmlGpuGetClock); using L=decltype(&mtmlDeviceInitMemory);
using M=decltype(&mtmlMemoryGetTotal); using N=decltype(&mtmlMemoryGetUsed); using O=decltype(&mtmlMemoryGetClock);
using P=decltype(&mtmlDeviceCountActiveVirtDevices); using Q=decltype(&mtmlDeviceGetMpcMode);
return sizeof(A)+sizeof(B)+sizeof(C)+sizeof(D)+sizeof(E)+sizeof(F)+sizeof(G)+sizeof(H)+sizeof(I)+sizeof(J)+sizeof(K)+sizeof(L)+sizeof(M)+sizeof(N)+sizeof(O)+sizeof(P)+sizeof(Q)==0; }" INFINI_RT_MTML_SDK_COMPATIBLE)
            unset(INFINI_RT_MTML_HAS_UTILIZATION CACHE)
            check_cxx_source_compiles("#if __has_include(<mtml.h>)
#include <mtml.h>
#else
#include <mtml_2.2.0.h>
#endif
int main() { using F=decltype(&mtmlGpuGetUtilization); return sizeof(F)==0; }" INFINI_RT_MTML_HAS_UTILIZATION)
            set(CMAKE_REQUIRED_INCLUDES "${_infinirt_saved_required_includes}")
            if(INFINI_RT_MTML_SDK_COMPATIBLE)
                target_sources(infinirt PRIVATE telemetry/moore.cc)
                target_include_directories(infinirt PRIVATE "${INFINI_RT_MTML_INCLUDE_DIR}")
                target_compile_definitions(infinirt PRIVATE INFINI_RT_HAS_MTML=1)
                if(INFINI_RT_MTML_HAS_UTILIZATION)
                    target_compile_definitions(infinirt PRIVATE INFINI_RT_MTML_HAS_UTILIZATION=1)
                endif()
                target_link_libraries(infinirt PRIVATE ${CMAKE_DL_LIBS})
                message(STATUS "InfiniRT telemetry: MTML adapter enabled")
            else()
                message(STATUS "InfiniRT telemetry: MTML or MUSA declarations incomplete")
            endif()
        endif()
    endif()
endif()

if(WITH_ASCEND)
    # The management SDK is optional and loaded dynamically. Compile this
    # first adapter only when both installed SDK headers declare every mapping
    # and metric function we use; no manually reconstructed ABI or stub link.
    find_path(INFINI_RT_DCMI_INCLUDE_DIR dcmi_interface_api.h
        HINTS "${ASCEND_ROOT}/driver/include" "${ASCEND_HOME}/include" "/usr/local/dcmi")
    infinirt_find_header_recursive(INFINI_RT_DCMI_INCLUDE_DIR
        NAMES dcmi_interface_api.h
        ROOTS "${ASCEND_ROOT}/driver/include" "${ASCEND_HOME}/include" "/usr/local/dcmi")
    if(INFINI_RT_DCMI_INCLUDE_DIR)
        target_compile_definitions(infinirt PRIVATE INFINI_RT_HAS_ASCEND_DCMI_HEADER=1)
        include(CheckCXXSourceCompiles)
        set(_infinirt_saved_required_includes "${CMAKE_REQUIRED_INCLUDES}")
        set(CMAKE_REQUIRED_INCLUDES "${INFINI_RT_ASCEND_INCLUDE_DIRS};${INFINI_RT_DCMI_INCLUDE_DIR}")
        unset(INFINI_RT_ASCEND_TELEMETRY_SDK_COMPATIBLE CACHE)
        check_cxx_source_compiles("#include <acl/acl.h>
#include <dcmi_interface_api.h>
int main() {
  using A = decltype(&aclrtGetLogicDevIdByUserDevId);
  using B = decltype(&dcmi_init);
  using C = decltype(&dcmi_get_card_id_device_id_from_logicid);
  using D = decltype(&dcmi_get_device_logic_id);
  using E = decltype(&dcmi_get_device_temperature);
  using F = decltype(&dcmi_get_device_power_info);
  return sizeof(A)+sizeof(B)+sizeof(C)+sizeof(D)+sizeof(E)+sizeof(F) == 0;
}" INFINI_RT_ASCEND_TELEMETRY_SDK_COMPATIBLE)
        unset(INFINI_RT_DCMI_HAS_UTILIZATION CACHE)
        check_cxx_source_compiles("#include <dcmi_interface_api.h>
int main() { using F=decltype(&dcmi_get_device_utilization_rate); return sizeof(F)==0; }" INFINI_RT_DCMI_HAS_UTILIZATION)
        unset(INFINI_RT_DCMI_HAS_FREQUENCY CACHE)
        check_cxx_source_compiles("#include <dcmi_interface_api.h>
int main() { using F=decltype(&dcmi_get_device_frequency); auto t=static_cast<enum dcmi_freq_type>(7); (void)t; return sizeof(F)==0; }" INFINI_RT_DCMI_HAS_FREQUENCY)
        unset(INFINI_RT_DCMI_HAS_HBM CACHE)
        check_cxx_source_compiles("#include <dcmi_interface_api.h>
int main() { struct dcmi_hbm_info h{}; (void)h.freq; using F=decltype(&dcmi_get_device_hbm_info); return sizeof(F)==0; }" INFINI_RT_DCMI_HAS_HBM)
        unset(INFINI_RT_DCMI_HAS_HBM_CAPACITY CACHE)
        check_cxx_source_compiles("#include <dcmi_interface_api.h>
int main() { struct dcmi_hbm_info h{}; (void)h.memory_size; (void)h.memory_usage; return 0; }" INFINI_RT_DCMI_HAS_HBM_CAPACITY)
        unset(INFINI_RT_DCMI_HAS_CHIP_INFO CACHE)
        check_cxx_source_compiles("#include <dcmi_interface_api.h>
int main() { struct dcmi_chip_info c{}; (void)c.chip_name; using F=decltype(&dcmi_get_device_chip_info); return sizeof(F)==0; }" INFINI_RT_DCMI_HAS_CHIP_INFO)
        unset(INFINI_RT_DCMI_HAS_PCIE_INFO CACHE)
        check_cxx_source_compiles("#include <dcmi_interface_api.h>
int main() { struct dcmi_pcie_info_all p{}; (void)p.domain; (void)p.bdf_busid; (void)p.bdf_deviceid; (void)p.bdf_funcid; using F=decltype(&dcmi_get_device_pcie_info_v2); return sizeof(F)==0; }" INFINI_RT_DCMI_HAS_PCIE_INFO)
        set(CMAKE_REQUIRED_INCLUDES "${_infinirt_saved_required_includes}")
        if(INFINI_RT_ASCEND_TELEMETRY_SDK_COMPATIBLE)
            target_sources(infinirt PRIVATE telemetry/ascend.cc)
            target_include_directories(infinirt PRIVATE "${INFINI_RT_DCMI_INCLUDE_DIR}")
            target_compile_definitions(infinirt PRIVATE INFINI_RT_HAS_ASCEND_DCMI=1)
            if(INFINI_RT_ASCEND_ASSUME_WHOLE)
                target_compile_definitions(infinirt PRIVATE INFINI_RT_ASCEND_ASSUME_WHOLE=1)
            endif()
            if(INFINI_RT_ASCEND_HBM_BW)
                target_compile_definitions(infinirt PRIVATE INFINI_RT_ASCEND_HBM_BW=1)
            endif()
            foreach(_optional UTILIZATION FREQUENCY HBM HBM_CAPACITY CHIP_INFO PCIE_INFO)
                if(INFINI_RT_DCMI_HAS_${_optional})
                    target_compile_definitions(infinirt PRIVATE INFINI_RT_DCMI_HAS_${_optional}=1)
                endif()
            endforeach()
            message(STATUS "InfiniRT telemetry: Ascend DCMI adapter compiled")
        else()
            message(STATUS "InfiniRT telemetry: installed Ascend SDK lacks required declarations")
        endif()
    else()
        message(STATUS "InfiniRT telemetry: DCMI headers not found; Ascend adapter unavailable")
    endif()
endif()
