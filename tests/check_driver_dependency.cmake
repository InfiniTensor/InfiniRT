execute_process(COMMAND "${READELF}" -d "${LIBRARY}"
    RESULT_VARIABLE status OUTPUT_VARIABLE dependencies)
if(NOT status EQUAL 0 OR dependencies MATCHES "NEEDED[^\n]*libcuda[.]so")
    message(FATAL_ERROR "The mixed runtime must load without libcuda.so")
endif()
