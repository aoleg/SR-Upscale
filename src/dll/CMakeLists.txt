# srupengine.dll: the engine behind the C interface of include/srup.h, for the application. Only the functions
# listed in srupengine.def are exported; no C++ type crosses the boundary.
add_library(srupengine SHARED dllmain.cpp srupengine.def)
target_link_libraries(srupengine PRIVATE srup_engine)
set_target_properties(srupengine PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin
    ARCHIVE_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/lib)
if(MSVC)
    target_compile_options(srupengine PRIVATE /W4 /utf-8 /permissive-)
endif()
