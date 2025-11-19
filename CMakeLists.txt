cmake_minimum_required(VERSION 3.18)
project(jetson-lidar-hybrid CUDA CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# 检测是否为ARM架构
if(CMAKE_SYSTEM_PROCESSOR MATCHES "aarch64|armv7l|armv8l")
    message(STATUS "Detected ARM architecture - enabling NEON optimization")
    set(ENABLE_NEON ON)
    add_compile_options(-mfpu=neon -march=armv8-a+simd)
else()
    message(STATUS "Non-ARM architecture detected")
    set(ENABLE_NEON OFF)
endif()

# 查找CUDA
find_package(CUDA REQUIRED)

# 包含目录
include_directories(${CMAKE_CURRENT_SOURCE_DIR}/src)

# 创建库
cuda_add_library(lidar_hybrid_lib STATIC
    src/lidar_hybrid_pipeline.cu
    src/neon_preprocessing.cpp
)

target_compile_options(lidar_hybrid_lib PRIVATE
    $<$<COMPILE_LANGUAGE:CUDA>:--generate-code arch=compute_53,code=sm_53>
)

# 主程序
cuda_add_executable(lidar_benchmark
    src/main.cpp
)

target_link_libraries(lidar_benchmark lidar_hybrid_lib)

# 优化标志
if(ENABLE_NEON)
    target_compile_options(lidar_hybrid_lib PUBLIC -O3 -mfpu=neon)
    target_compile_options(lidar_benchmark PUBLIC -O3 -mfpu=neon)
else()
    target_compile_options(lidar_hybrid_lib PUBLIC -O3)
    target_compile_options(lidar_benchmark PUBLIC -O3)
endif()

# CUDA优化
set(CUDA_NVCC_FLAGS ${CUDA_NVCC_FLAGS} -O3 --use_fast_math)

message(STATUS "Build configuration:")
message(STATUS "  NEON: ${ENABLE_NEON}")
message(STATUS "  CUDA Compute Capability: sm_53")