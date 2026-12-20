# The video module (plain C++, no WinRT, no engine): reader, writer, resumable jobs, output modes. It links FFmpeg
# (cmake/ffmpeg.cmake) delay-loaded, so programs that link it load the FFmpeg DLLs only when a video is opened.
add_library(srup_video STATIC
    VideoTypes.cpp
    Internal.cpp
    FFmpegRuntime.cpp
    Reader.cpp)
target_include_directories(srup_video PUBLIC ${CMAKE_CURRENT_SOURCE_DIR})
target_link_libraries(srup_video PUBLIC srup_ffmpeg)
if(MSVC)
    target_compile_options(srup_video PRIVATE /W4 /utf-8 /permissive-)
endif()
