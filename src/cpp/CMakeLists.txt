cmake_minimum_required(VERSION 3.18 FATAL_ERROR)
project(order_book_inference CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# -----------------------------------------------------------------------
# Locate libtorch
#
# Priority order:
#   1. -DCMAKE_PREFIX_PATH=/path/to/libtorch passed to cmake
#   2. TORCH_DIR environment variable
#   3. libtorch/ subdirectory next to this CMakeLists.txt (local install)
#
# To download libtorch:
#   https://pytorch.org/get-started/locally/
#   Select: LibTorch, C++, your CUDA version, Linux/Mac
# -----------------------------------------------------------------------
if(NOT DEFINED CMAKE_PREFIX_PATH)
    if(DEFINED ENV{TORCH_DIR})
        set(CMAKE_PREFIX_PATH $ENV{TORCH_DIR})
    elseif(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/libtorch")
        set(CMAKE_PREFIX_PATH "${CMAKE_CURRENT_SOURCE_DIR}/libtorch")
    endif()
endif()

find_package(Torch REQUIRED)

# -----------------------------------------------------------------------
# Target
# -----------------------------------------------------------------------
add_executable(inference inference.cpp)

target_link_libraries(inference "${TORCH_LIBRARIES}")
target_compile_options(inference PRIVATE ${TORCH_CXX_FLAGS})

# libtorch requires C++14 minimum; we use C++17
set_property(TARGET inference PROPERTY CXX_STANDARD 17)

# -----------------------------------------------------------------------
# On Linux, libtorch shared libs need to be findable at runtime.
# Copy them next to the binary so it runs without LD_LIBRARY_PATH tricks.
# -----------------------------------------------------------------------
if(UNIX AND NOT APPLE)
    file(GLOB TORCH_DLLS "${TORCH_INSTALL_PREFIX}/lib/*.so*")
    add_custom_command(TARGET inference POST_BUILD
        COMMAND ${CMAKE_COMMAND} -E copy_if_different
            ${TORCH_DLLS}
            $<TARGET_FILE_DIR:inference>
        COMMENT "Copying libtorch shared libraries next to binary"
    )
endif()

message(STATUS "Torch version: ${Torch_VERSION}")
message(STATUS "Torch libraries: ${TORCH_LIBRARIES}")
