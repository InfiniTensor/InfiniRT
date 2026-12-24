# Keep the historical symbols in the same shared library as the new API.
target_sources(infinirt PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/reusable_memory_pool.cc")
target_include_directories(infinirt PUBLIC
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>)
install(DIRECTORY include/ DESTINATION "${CMAKE_INSTALL_INCLUDEDIR}")
