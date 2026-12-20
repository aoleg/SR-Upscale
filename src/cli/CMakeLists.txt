# the manifest: paths longer than 260 characters where Windows allows them, as in the application and its launcher
add_executable(srupscale main.cpp srupscale.rc srupscale-cli.manifest)
target_link_libraries(srupscale PRIVATE srup_engine)
set_target_properties(srupscale PROPERTIES OUTPUT_NAME srupscale-cli RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin)
if(MSVC)
    # Only for the C++ source: CMake passes compile options to the resource compiler too, which knows none of these.
    target_compile_options(srupscale PRIVATE "$<$<COMPILE_LANGUAGE:CXX>:/W4;/utf-8;/permissive->")
endif()
