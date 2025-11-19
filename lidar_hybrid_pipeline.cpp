#include <cuda_runtime.h>
#include <arm_neon.h>
#include <thread>
#include <queue>
#include <mutex>

// ============ 结构定义 ============
struct Point {
    float x, y, z, intensity;
};

struct PipelineBuffers {
    Point* cpu_input;      // 原始输入 (pinned)
    Point* cpu_output;     // NEON处理后 (pinned)
    Point* gpu_input;      // GPU上的输入
    Point* gpu_output;     // GPU上的输出
    size_t capacity;
};

// ============ NEON预处理内核 ============
// 使用NEON优化的点云坐标变换
void neon_transform_points(Point* input, Point* output, 
                           size_t count,
                           float32x4_t transform[4]) {
    // 每次处理4个点 (NEON 128-bit = 4×float32)
    for (size_t i = 0; i < count; i += 4) {
        if (i + 4 <= count) {
            // 加载4个点的X坐标
            float32x4_t x = vld1q_f32(&input[i].x);
            float32x4_t y = vld1q_f32(&input[i].y);
            float32x4_t z = vld1q_f32(&input[i].z);
            
            // NEON向量化矩阵乘法 (简化版)
            float32x4_t out_x = vmulq_f32(x, transform[0]);
            out_x = vaddq_f32(out_x, vmulq_f32(y, transform[1]));
            
            // 存储结果
            vst1q_f32(&output[i].x, out_x);
            vst1q_f32(&output[i].y, y);  // 简化示例
            vst1q_f32(&output[i].z, z);
        }
    }
}

// ============ 距离过滤 (NEON优化) ============
size_t neon_distance_filter(Point* points, Point* out_points,
                            size_t count, float min_dist, float max_dist) {
    size_t filtered_count = 0;
    float threshold_sq_min = min_dist * min_dist;
    float threshold_sq_max = max_dist * max_dist;
    float32x4_t min_thresh = vdupq_n_f32(threshold_sq_min);
    float32x4_t max_thresh = vdupq_n_f32(threshold_sq_max);
    
    for (size_t i = 0; i < count; ++i) {
        float dist_sq = points[i].x * points[i].x + 
                       points[i].y * points[i].y + 
                       points[i].z * points[i].z;
        
        if (dist_sq >= threshold_sq_min && dist_sq <= threshold_sq_max) {
            out_points[filtered_count++] = points[i];
        }
    }
    return filtered_count;
}

// ============ CUDA处理内核 ============
__global__ void cuda_voxel_grid_kernel(Point* points, size_t count,
                                        float voxel_size,
                                        int* voxel_count) {
    size_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < count) {
        // 体素网格计算
        int vx = (int)(points[idx].x / voxel_size);
        int vy = (int)(points[idx].y / voxel_size);
        int vz = (int)(points[idx].z / voxel_size);
        
        // 计算体素哈希值并递增计数
        int voxel_id = vx * 73856093 ^ vy * 19349663 ^ vz * 83492791;
        atomicAdd(&voxel_count[voxel_id % 1000000], 1);
    }
}

// ============ 主管道类 ============
class LidarHybridPipeline {
public:
    PipelineBuffers buffers;
    cudaStream_t stream;
    
    LidarHybridPipeline(size_t point_capacity) {
        // 1. 分配CPU pinned内存 (GPU可以DMA访问)
        cudaMallocHost(&buffers.cpu_input, 
                      point_capacity * sizeof(Point));
        cudaMallocHost(&buffers.cpu_output, 
                      point_capacity * sizeof(Point));
        
        // 2. 分配GPU内存
        cudaMalloc(&buffers.gpu_input, 
                  point_capacity * sizeof(Point));
        cudaMalloc(&buffers.gpu_output, 
                  point_capacity * sizeof(Point));
        
        buffers.capacity = point_capacity;
        
        // 3. 创建CUDA流用于异步操作
        cudaStreamCreate(&stream);
    }
    
    ~LidarHybridPipeline() {
        cudaFreeHost(buffers.cpu_input);
        cudaFreeHost(buffers.cpu_output);
        cudaFree(buffers.gpu_input);
        cudaFree(buffers.gpu_output);
        cudaStreamDestroy(stream);
    }
    
    // 处理单批数据
    void process_batch(Point* raw_points, size_t count) {
        // ========== 第1阶段：NEON预处理 ==========
        auto t_neon_start = std::chrono::high_resolution_clock::now();
        
        // 坐标变换（NEON优化）
        float32x4_t transform[4] = {
            vdupq_n_f32(1.0f), vdupq_n_f32(0.0f), vdupq_n_f32(0.0f), {}
        };
        neon_transform_points(raw_points, buffers.cpu_output, count, transform);
        
        // 距离过滤（NEON优化）
        size_t filtered_count = neon_distance_filter(
            buffers.cpu_output, buffers.cpu_output, count, 0.1f, 100.0f
        );
        
        auto t_neon_end = std::chrono::high_resolution_clock::now();
        auto neon_time = std::chrono::duration_cast<std::chrono::milliseconds>
                         (t_neon_end - t_neon_start).count();
        
        printf("[NEON] Processed %zu points in %ld ms\n", 
               filtered_count, neon_time);
        
        // ========== 第2阶段：异步上传到GPU ==========
        auto t_upload_start = std::chrono::high_resolution_clock::now();
        
        // 使用async copy，不阻塞CPU
        cudaMemcpyAsync(buffers.gpu_input, buffers.cpu_output,
                       filtered_count * sizeof(Point),
                       cudaMemcpyHostToDevice, stream);
        
        auto t_upload_end = std::chrono::high_resolution_clock::now();
        auto upload_time = std::chrono::duration_cast<std::chrono::milliseconds>
                          (t_upload_end - t_upload_start).count();
        
        printf("[Upload] H2D transfer in %ld ms\n", upload_time);
        
        // ========== 第3阶段：CUDA处理 ==========
        auto t_cuda_start = std::chrono::high_resolution_clock::now();
        
        int threads_per_block = 256;
        int blocks = (filtered_count + threads_per_block - 1) / threads_per_block;
        
        int* gpu_voxel_count;
        cudaMalloc(&gpu_voxel_count, 1000000 * sizeof(int));
        cudaMemset(gpu_voxel_count, 0, 1000000 * sizeof(int));
        
        cuda_voxel_grid_kernel<<<blocks, threads_per_block, 0, stream>>>(
            buffers.gpu_input, filtered_count, 0.1f, gpu_voxel_count
        );
        
        auto t_cuda_end = std::chrono::high_resolution_clock::now();
        auto cuda_time = std::chrono::duration_cast<std::chrono::milliseconds>
                        (t_cuda_end - t_cuda_start).count();
        
        printf("[CUDA] GPU processing in %ld ms\n", cuda_time);
        
        // ========== 第4阶段：异步下载结果 ==========
        cudaMemcpyAsync(buffers.cpu_output, buffers.gpu_output,
                       filtered_count * sizeof(Point),
                       cudaMemcpyDeviceToHost, stream);
        
        // 同步确保完成
        cudaStreamSynchronize(stream);
        
        printf("[Total] Complete pipeline: %ld + %ld + %ld ms\n",
               neon_time, upload_time, cuda_time);
        
        cudaFree(gpu_voxel_count);
    }
};