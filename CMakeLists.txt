cmake_minimum_required(VERSION 3.24)
project(Audio2DReader LANGUAGES C CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# The official OpenCV package does not know toolsets newer than VS 2022, but its binaries work with them.
if(MSVC_VERSION GREATER_EQUAL 1950)
    set(OpenCV_ARCH x64)
    set(OpenCV_RUNTIME vc16)
endif()
find_package(OpenCV REQUIRED HINTS C:/opencv/build)
find_package(OpenGL REQUIRED)

include(FetchContent)
set(GLFW_BUILD_DOCS OFF)
set(GLFW_BUILD_TESTS OFF)
set(GLFW_BUILD_EXAMPLES OFF)
set(GLFW_INSTALL OFF)
# Only the sources of imgui and miniaudio are used, so SOURCE_SUBDIR skips their own CMake projects.
FetchContent_Declare(glfw URL https://github.com/glfw/glfw/archive/refs/tags/3.4.tar.gz)
FetchContent_Declare(imgui URL https://github.com/ocornut/imgui/archive/refs/tags/v1.93.1.tar.gz SOURCE_SUBDIR none)
FetchContent_Declare(miniaudio URL https://github.com/mackron/miniaudio/archive/refs/tags/0.11.25.tar.gz SOURCE_SUBDIR none)
FetchContent_MakeAvailable(glfw imgui miniaudio)

add_library(core STATIC src/camera.cpp src/disc.cpp src/engraving.cpp src/sonogram.cpp src/strip.cpp src/synth.cpp src/video.cpp)
target_include_directories(core PUBLIC src)
target_link_libraries(core PUBLIC ${OpenCV_LIBS})

add_library(ui STATIC
    src/app.cpp
    src/interface.cpp
    src/sound.cpp
    src/miniaudio.cpp
    ${imgui_SOURCE_DIR}/imgui.cpp
    ${imgui_SOURCE_DIR}/imgui_draw.cpp
    ${imgui_SOURCE_DIR}/imgui_tables.cpp
    ${imgui_SOURCE_DIR}/imgui_widgets.cpp
    ${imgui_SOURCE_DIR}/backends/imgui_impl_glfw.cpp
    ${imgui_SOURCE_DIR}/backends/imgui_impl_opengl3.cpp)
target_include_directories(ui PUBLIC
    ${imgui_SOURCE_DIR} ${imgui_SOURCE_DIR}/backends ${miniaudio_SOURCE_DIR})
target_link_libraries(ui PUBLIC core glfw OpenGL::GL)

add_executable(Audio2DReader WIN32 src/main.cpp src/icon.rc)
target_link_libraries(Audio2DReader PRIVATE ui)

enable_testing()
add_executable(tests tests/tests.cpp)
target_link_libraries(tests PRIVATE ui)
add_test(NAME tests COMMAND tests)

if(MSVC)
    target_compile_options(core PRIVATE /W4)
    target_link_options(Audio2DReader PRIVATE /ENTRY:wmainCRTStartup)
endif()

if(WIN32)
    file(GLOB OPENCV_FFMPEG "${OpenCV_DIR}/x64/vc*/bin/opencv_videoio_ffmpeg*_64.dll")
    foreach(target Audio2DReader tests)
        add_custom_command(TARGET ${target} POST_BUILD COMMAND ${CMAKE_COMMAND} -E copy_if_different
            $<TARGET_RUNTIME_DLLS:${target}> ${OPENCV_FFMPEG} $<TARGET_FILE_DIR:${target}> COMMAND_EXPAND_LISTS)
    endforeach()
endif()
