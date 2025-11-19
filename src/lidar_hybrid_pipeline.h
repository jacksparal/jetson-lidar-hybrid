#pragma once

#include <cuda_runtime.h>
#include <vector>
#include "performance_profiler.h"

// ============ 数据结构 ============
struct Point3D {
    float x, y, z, intensity;
    
    Point3D() = default;
    Point3D(float x, float y, float z, float intensity = 0.0f)
        : x(x), y(y), z(z), intensity(intensity) {}
    
    float distance_sq() const {
        return x*x + y*y + z*z;
    }
};

// ============ NEON预处理函数声明 ============
namespace NEON {
    // 坐标变换（NEON优化）
    void transform_points(const Point3D* input, Point3D* output,
                         size_t count, float tx, float ty, float tz);
    
    // 距离过滤（NEON优化）
    size_t distance_filter(const Point3D* input, Point3D* output,
                          size_t count, float min_dist, float max_dist);
    
    // 强度滤波（NEON优化）
    size_t intensity_filter(const Point3D* input, Point3D* output,
                           size_t count, float min_intensity);
}

// ============ CUDA处理函数声明 ============
namespace CUDA {
    // 体素网格处理
    void voxel_grid_filter(const Point3D* input_gpu, Point3D* output_gpu,
                          size_t count, float voxel_size,
                          size_t* output_count, cudaStream_t stream);
    
    // 距离场计算
    void compute_distance_field(const Point3D* points_gpu, float* distance_field,
                               size_t count, size_t grid_size, cudaStream_t stream);
}

// ============ 混合管道类 ============
class LidarHybridPipeline {
public:
    struct Config {
        size_t max_points = 500000;
        float voxel_size = 0.1f;
        float min_distance = 0.1f;
        float max_distance = 100.0f;
        float min_intensity = 0.0f;
        bool use_pinned_memory = true;
        bool use_async_transfers = true;
    };
    
    explicit LidarHybridPipeline(const Config& cfg = Config());
    ~LidarHybridPipeline();
    
    // 禁止拷贝
    LidarHybridPipeline(const LidarHybridPipeline&) = delete;
    LidarHybridPipeline& operator=(const LidarHybridPipeline&) = delete;
    
    // 处理单批数据
    void process_batch(const std::vector<Point3D>& input_points,
                      std::vector<Point3D>& output_points,
                      PerformanceProfiler& profiler);
    
    // 获取性能统计
    void print_stats() const;
    
    // 获取配置
    const Config& get_config() const { return config; }
    
private:
    Config config;
    
    // CPU内存 (pinned)
    Point3D* cpu_input_buffer;
    Point3D* cpu_output_buffer;
    Point3D* cpu_intermediate_buffer;
    
    // GPU内存
    Point3D* gpu_input_buffer;
    Point3D* gpu_output_buffer;
    
    // CUDA流
    cudaStream_t stream;
    
    // 统计信息
    struct Stats {
        size_t total_processed = 0;
        size_t iterations = 0;
    } stats;
};