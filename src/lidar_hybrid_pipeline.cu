#include "lidar_hybrid_pipeline.h"
#include <cstring>
#include <iostream>

// ========== CUDA Kernel: 体素网格过滤 ==========
__global__ void voxel_grid_filter_kernel(const Point3D* input, Point3D* output,
                                         size_t count, float voxel_size,
                                         size_t* output_count) {
    size_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx < count) {
        // 计算体素坐标
        int vx = (int)(input[idx].x / voxel_size);
        int vy = (int)(input[idx].y / voxel_size);
        int vz = (int)(input[idx].z / voxel_size);
        
        // 简单的分流：根据体素坐标奇偶性决定是否保留
        int voxel_hash = (vx + vy + vz) & 1;
        
        if (voxel_hash == 0) {
            size_t out_idx = atomicAdd((unsigned long long*)output_count, 1ULL);
            if (out_idx < count) {
                output[out_idx] = input[idx];
            }
        }
    }
}

// ========== CUDA Kernel: 距离场计算 ==========
__global__ void distance_field_kernel(const Point3D* points, float* distance_field,
                                     size_t count, size_t grid_size) {
    size_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx < grid_size * grid_size) {
        float min_dist = 1e6f;
        int gx = idx % grid_size;
        int gy = idx / grid_size;
        
        float grid_x = (float)gx * 0.1f;
        float grid_y = (float)gy * 0.1f;
        
        for (size_t i = 0; i < count; ++i) {
            float dx = points[i].x - grid_x;
            float dy = points[i].y - grid_y;
            float dist = sqrtf(dx*dx + dy*dy);
            min_dist = fminf(min_dist, dist);
        }
        
        distance_field[idx] = min_dist;
    }
}

namespace CUDA {

void voxel_grid_filter(const Point3D* input_gpu, Point3D* output_gpu,
                      size_t count, float voxel_size,
                      size_t* output_count, cudaStream_t stream) {
    size_t* dev_count;
    cudaMalloc(&dev_count, sizeof(size_t));
    cudaMemsetAsync(dev_count, 0, sizeof(size_t), stream);
    
    int threads = 256;
    int blocks = (count + threads - 1) / threads;
    
    voxel_grid_filter_kernel<<<blocks, threads, 0, stream>>>(
        input_gpu, output_gpu, count, voxel_size, dev_count
    );
    
    cudaMemcpyAsync(output_count, dev_count, sizeof(size_t),
                   cudaMemcpyDeviceToHost, stream);
    
    cudaStreamSynchronize(stream);
    cudaFree(dev_count);
}

void compute_distance_field(const Point3D* points_gpu, float* distance_field,
                           size_t count, size_t grid_size, cudaStream_t stream) {
    int threads = 256;
    int blocks = (grid_size * grid_size + threads - 1) / threads;
    
    distance_field_kernel<<<blocks, threads, 0, stream>>>(
        points_gpu, distance_field, count, grid_size
    );
}

}  // namespace CUDA

// ========== LidarHybridPipeline 实现 ==========
LidarHybridPipeline::LidarHybridPipeline(const Config& cfg)
    : config(cfg) {
    
    // 分配CPU pinned内存
    if (config.use_pinned_memory) {
        cudaMallocHost(&cpu_input_buffer, config.max_points * sizeof(Point3D));
        cudaMallocHost(&cpu_output_buffer, config.max_points * sizeof(Point3D));
        cudaMallocHost(&cpu_intermediate_buffer, config.max_points * sizeof(Point3D));
    } else {
        cpu_input_buffer = new Point3D[config.max_points];
        cpu_output_buffer = new Point3D[config.max_points];
        cpu_intermediate_buffer = new Point3D[config.max_points];
    }
    
    // 分配GPU内存
    cudaMalloc(&gpu_input_buffer, config.max_points * sizeof(Point3D));
    cudaMalloc(&gpu_output_buffer, config.max_points * sizeof(Point3D));
    
    // 创建CUDA流
    cudaStreamCreate(&stream);
}

LidarHybridPipeline::~LidarHybridPipeline() {
    // 释放GPU内存
    if (gpu_input_buffer) cudaFree(gpu_input_buffer);
    if (gpu_output_buffer) cudaFree(gpu_output_buffer);
    
    // 释放CPU内存
    if (config.use_pinned_memory) {
        cudaFreeHost(cpu_input_buffer);
        cudaFreeHost(cpu_output_buffer);
        cudaFreeHost(cpu_intermediate_buffer);
    } else {
        delete[] cpu_input_buffer;
        delete[] cpu_output_buffer;
        delete[] cpu_intermediate_buffer;
    }
    
    // 释放CUDA流
    if (stream) cudaStreamDestroy(stream);
}

void LidarHybridPipeline::process_batch(const std::vector<Point3D>& input_points,
                                       std::vector<Point3D>& output_points,
                                       PerformanceProfiler& profiler) {
    size_t count = input_points.size();
    if (count == 0 || count > config.max_points) return;
    
    // ========== 第1阶段：NEON预处理 ==========
    profiler.start("NEON-Preprocess");
    
    // 复制输入数据到CPU缓冲
    std::memcpy(cpu_input_buffer, input_points.data(), count * sizeof(Point3D));
    
    // 坐标变换
    NEON::transform_points(cpu_input_buffer, cpu_intermediate_buffer,
                          count, 0.0f, 0.0f, 0.0f);
    
    // 距离过滤
    size_t filtered_count = NEON::distance_filter(
        cpu_intermediate_buffer, cpu_output_buffer, count,
        config.min_distance, config.max_distance
    );
    
    // 强度过滤
    size_t final_count = NEON::intensity_filter(
        cpu_output_buffer, cpu_intermediate_buffer, filtered_count,
        config.min_intensity
    );
    
    profiler.end();
    
    if (final_count == 0) {
        output_points.clear();
        return;
    }
    
    // ========== 第2阶段：异步上传到GPU ==========
    profiler.start("H2D-Transfer");
    
    if (config.use_async_transfers) {
        cudaMemcpyAsync(gpu_input_buffer, cpu_intermediate_buffer,
                       final_count * sizeof(Point3D),
                       cudaMemcpyHostToDevice, stream);
    } else {
        cudaMemcpy(gpu_input_buffer, cpu_intermediate_buffer,
                  final_count * sizeof(Point3D),
                  cudaMemcpyHostToDevice);
    }
    
    profiler.end();
    
    // ========== 第3阶段：CUDA处理 ==========
    profiler.start("CUDA-Processing");
    
    size_t output_count = 0;
    CUDA::voxel_grid_filter(gpu_input_buffer, gpu_output_buffer,
                           final_count, config.voxel_size,
                           &output_count, stream);
    
    if (config.use_async_transfers) {
        cudaStreamSynchronize(stream);
    }
    
    profiler.end();
    
    // ========== 第4阶段：异步下载结果 ==========
    profiler.start("D2H-Transfer");
    
    if (output_count > config.max_points) output_count = config.max_points;
    
    if (config.use_async_transfers) {
        cudaMemcpyAsync(cpu_output_buffer, gpu_output_buffer,
                       output_count * sizeof(Point3D),
                       cudaMemcpyDeviceToHost, stream);
        cudaStreamSynchronize(stream);
    } else {
        cudaMemcpy(cpu_output_buffer, gpu_output_buffer,
                  output_count * sizeof(Point3D),
                  cudaMemcpyDeviceToHost);
    }
    
    profiler.end();
    
    // 复制结果
    output_points.assign(cpu_output_buffer, cpu_output_buffer + output_count);
    
    stats.total_processed += count;
    stats.iterations++;
}

void LidarHybridPipeline::print_stats() const {
    std::cout << "\nPipeline Statistics:\n";
    std::cout << "  Total Points Processed: " << stats.total_processed << "\n";
    std::cout << "  Total Iterations: " << stats.iterations << "\n";
}