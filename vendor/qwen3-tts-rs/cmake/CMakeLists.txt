# SPDX-License-Identifier: Apache-2.0
#
# Written for the `tts` project in 2026.
#
# Builds mlx-c with MLX as static libraries, but without the GPU kernels. Kernels compiled with
# Metal toolchain 32023.928 produce wrong results, so the program uses the kernel file of the
# official release instead (scripts/fetch-metallib.sh).

cmake_minimum_required(VERSION 3.25)
project(tts-mlx LANGUAGES C CXX)

set(MLX_C_BUILD_EXAMPLES OFF)

# On Linux, MLX comes with its CUDA kernels from the official Python package; build.rs sets MLX_DIR.
# So neither the CUDA compiler nor its headers are needed.
if(NOT APPLE)
  set(MLX_C_USE_SYSTEM_MLX ON)
  find_package(MLX 0.30.6 EXACT REQUIRED CONFIG)
  add_subdirectory(${CMAKE_CURRENT_SOURCE_DIR}/../mlx-c mlx-c)
  return()
endif()

include(FetchContent)

# FetchContent uses the first declaration of a name, so this one replaces the one in mlx-c.
FetchContent_Declare(
  mlx
  GIT_REPOSITORY https://github.com/ml-explore/mlx.git
  GIT_TAG 185b06d9efc1c869540eccfb5baff853fff3659d # v0.30.6
  PATCH_COMMAND
    /usr/bin/sed -i "" "s/^add_dependencies(mlx mlx-metallib)$//"
    mlx/backend/metal/kernels/CMakeLists.txt
  UPDATE_DISCONNECTED ON)

add_subdirectory(${CMAKE_CURRENT_SOURCE_DIR}/../mlx-c mlx-c)

# MLX asks the Metal compiler for its version and silently leaves out the fast code for the M5 GPU
# if there is no answer.
get_directory_property(metal_version DIRECTORY ${mlx_SOURCE_DIR} DEFINITION MLX_METAL_VERSION)
if(NOT metal_version GREATER_EQUAL 400)
  message(FATAL_ERROR "The Metal toolchain is missing or too old (version '${metal_version}'). "
                      "Install it with: xcodebuild -downloadComponent MetalToolchain")
endif()
