# Compile the adapter with exactly the optional SDK calls used by this build.
# The management library is loaded at runtime and need not be installed here.
function(infinirt_check_telemetry_adapter result backend includes)
    set(root "${CMAKE_CURRENT_FUNCTION_LIST_DIR}/..")
    list(APPEND includes "${root}/include" "${root}/generated/include")
    set(CMAKE_TRY_COMPILE_TARGET_TYPE STATIC_LIBRARY)
    unset(_adapter_compiles CACHE)
    try_compile(_adapter_compiles
        "${CMAKE_CURRENT_BINARY_DIR}/CMakeFiles/CheckTelemetry-${backend}"
        "${root}/src/telemetry/${backend}.cc"
        CMAKE_FLAGS "-DINCLUDE_DIRECTORIES:STRING=${includes}"
        COMPILE_DEFINITIONS ${ARGN}
        CXX_STANDARD 17 CXX_STANDARD_REQUIRED ON
        OUTPUT_VARIABLE probe_output)
    if(NOT _adapter_compiles)
        message(VERBOSE "InfiniRT ${backend} telemetry probe: ${probe_output}")
    endif()
    set(${result} "${_adapter_compiles}" PARENT_SCOPE)
endfunction()

function(infinirt_add_telemetry_adapter backend sdk)
    cmake_parse_arguments(ADAPTER "" "ENABLE" "HEADERS;RUNTIME;FEATURES" ${ARGN})
    set(includes ${ADAPTER_HEADERS} ${ADAPTER_RUNTIME})
    set(flags)
    foreach(feature IN LISTS ADAPTER_FEATURES)
        list(APPEND flags "-DINFINI_RT_${sdk}_HAS_${feature}=1")
    endforeach()

    # Usually a single compile suffices. For older SDKs probe the optional
    # groups incrementally, keeping every combination known to compile.
    infinirt_check_telemetry_adapter(compatible ${backend} "${includes}" ${flags})
    if(NOT compatible AND flags)
        infinirt_check_telemetry_adapter(compatible ${backend} "${includes}")
        if(compatible)
            set(candidates ${flags})
            set(flags)
            foreach(flag IN LISTS candidates)
                infinirt_check_telemetry_adapter(supported ${backend} "${includes}" ${flags} "${flag}")
                if(supported)
                    list(APPEND flags "${flag}")
                endif()
            endforeach()
        endif()
    endif()
    if(NOT compatible)
        message(STATUS "InfiniRT telemetry: incompatible ${sdk} SDK, adapter disabled")
        return()
    endif()

    if(NOT ADAPTER_ENABLE)
        set(ADAPTER_ENABLE "${sdk}")
    endif()
    set(source "telemetry/${backend}.cc")
    target_sources(infinirt PRIVATE "${source}")
    set_source_files_properties("${source}" PROPERTIES
        INCLUDE_DIRECTORIES "${ADAPTER_HEADERS}"
        COMPILE_OPTIONS "${flags}")
    target_compile_definitions(infinirt PRIVATE "INFINI_RT_HAS_${ADAPTER_ENABLE}=1")
    target_link_libraries(infinirt PRIVATE ${CMAKE_DL_LIBS})
    message(STATUS "InfiniRT telemetry: ${sdk} adapter enabled")
endfunction()
