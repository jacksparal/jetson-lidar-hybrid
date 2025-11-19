#include "lidar_hybrid_pipeline.h"
#include "performance_profiler.h"
#include <iostream>
#include <random>
#include <iomanip>

/**
 * 生成随机点云数据
 */
std::vector<Point3D> generate_random_point_cloud(size_t count, 
                                                  float radius = 50.0f) {
    std::vector<Point3D> points;
    points.reserve(count);
    
    std::mt19937 gen(12345);  // 固定种子保证可重复
    std::uniform_real_distribution<float> dist(-radius, radius);
    std::uniform_real_distribution<float> intensity_dist(0.0f, 1.0f);
    
    for (size_t i = 0; i < count; ++i) {
        float x = dist(gen);
        float y = dist(gen);
        float z = dist(gen);
        float intensity = intensity_dist(gen);
        points.emplace_back(x, y, z, intensity);
    }
    
    return points;
}

int main() {
    std::cout << "\n" << std::string(80, '=') << "\n";
    std::cout << "NEON + CUDA Hybrid Lidar Point Cloud Processing Benchmark\n";
    std::cout << "Jetson Nano Platform\n";
    std::cout << std::string(80, '=') << "\n\n";
    
    // ========== 配置 ==========
    LidarHybridPipeline::Config config;
    config.max_points = 500000;
    config.voxel_size = 0.1f;
    config.min_distance = 0.1f;
    config.max_distance = 100.0f;
    config.min_intensity = 0.2f;
    config.use_pinned_memory = true;
    config.use_async_transfers = true;
    
    std::cout << "Configuration:\n";
    std::cout << "  Max Points: " << config.max_points << "\n";
    std::cout << "  Voxel Size: " << config.voxel_size << " m\n";
    std::cout << "  Distance Range: [" << config.min_distance << ", "
              << config.max_distance << "] m\n";
    std::cout << "  Min Intensity: " << config.min_intensity << "\n";
    std::cout << "  Pinned Memory: " << (config.use_pinned_memory ? "ON" : "OFF") << "\n";
    std::cout << "  Async Transfers: " << (config.use_async_transfers ? "ON" : "OFF") << "\n\n";
    
    // ========== 初始化管道 ==========
    LidarHybridPipeline pipeline(config);
    PerformanceProfiler profiler;
    
    std::cout << "Pipeline initialized. Generating test data...\n\n";
    
    // ========== 运行多次迭代的基准测试 ==========
    int num_iterations = 10;
    std::vector<size_t> output_sizes;
    
    for (int iter = 0; iter < num_iterations; ++iter) {
        // 生成新的点云数据
        auto input_cloud = generate_random_point_cloud(config.max_points);
        
        // 处理
        std::vector<Point3D> output_cloud;
        pipeline.process_batch(input_cloud, output_cloud, profiler);
        
        output_sizes.push_back(output_cloud.size());
        
        if (iter == 0) {
            profiler.print_timeline(iter);
            std::cout << "\n  Input points: " << input_cloud.size() << "\n";
            std::cout << "  Output points: " << output_cloud.size() << "\n";
        }
    }
    
    // ========== 打印统计信息 ==========
    profiler.print_summary();
    
    std::cout << "\nOutput Size Statistics:\n";
    std::cout << "  Average output points: ";
    size_t total_output = 0;
    for (size_t s : output_sizes) total_output += s;
    std::cout << total_output / output_sizes.size() << "\n";
    
    pipeline.print_stats();
    
    // ========== 性能分析 ==========
    std::cout << "\n" << std::string(80, '=') << "\n";
    std::cout << "Performance Analysis\n";
    std::cout << std::string(80, '=') << "\n\n";
    
    auto neon_stage = profiler.get_stage("NEON-Preprocess");
    auto h2d_stage = profiler.get_stage("H2D-Transfer");
    auto cuda_stage = profiler.get_stage("CUDA-Processing");
    auto d2h_stage = profiler.get_stage("D2H-Transfer");
    
    if (neon_stage && h2d_stage && cuda_stage && d2h_stage) {
        double total = neon_stage->mean() + h2d_stage->mean() + 
                      cuda_stage->mean() + d2h_stage->mean();
        
        std::cout << "Pipeline Time Distribution (Mean):\n\n";
        std::cout << std::left << std::setw(20) << "Stage"
                  << std::setw(15) << "Time (ms)"
                  << std::setw(15) << "Percentage\n";
        std::cout << std::string(50, '-') << "\n";
        
        double neon_pct = (neon_stage->mean() / total) * 100.0;
        double h2d_pct = (h2d_stage->mean() / total) * 100.0;
        double cuda_pct = (cuda_stage->mean() / total) * 100.0;
        double d2h_pct = (d2h_stage->mean() / total) * 100.0;
        
        std::cout << std::left << std::setw(20) << "NEON-Preprocess"
                  << std::setw(15) << std::fixed << std::setprecision(3) 
                  << neon_stage->mean()
                  << std::setw(15) << std::fixed << std::setprecision(1) 
                  << neon_pct << "%\n";
        
        std::cout << std::left << std::setw(20) << "H2D-Transfer"
                  << std::setw(15) << std::fixed << std::setprecision(3) 
                  << h2d_stage->mean()
                  << std::setw(15) << std::fixed << std::setprecision(1) 
                  << h2d_pct << "%\n";
        
        std::cout << std::left << std::setw(20) << "CUDA-Processing"
                  << std::setw(15) << std::fixed << std::setprecision(3) 
                  << cuda_stage->mean()
                  << std::setw(15) << std::fixed << std::setprecision(1) 
                  << cuda_pct << "%\n";
        
        std::cout << std::left << std::setw(20) << "D2H-Transfer"
                  << std::setw(15) << std::fixed << std::setprecision(3) 
                  << d2h_stage->mean()
                  << std::setw(15) << std::fixed << std::setprecision(1) 
                  << d2h_pct << "%\n";
        
        std::cout << std::string(50, '-') << "\n";
        std::cout << std::left << std::setw(20) << "TOTAL"
                  << std::setw(15) << std::fixed << std::setprecision(3) 
                  << total << "\n\n";
        
        // 性能建议
        std::cout << "Performance Recommendations:\n";
        if (h2d_pct > 40) {
            std::cout << "  ⚠ H2D transfer is a bottleneck (" << std::fixed 
                      << std::setprecision(1) << h2d_pct << "%)\n"
                      << "    - Consider increasing batch size\n"
                      << "    - Ensure pinned memory is enabled\n";
        }
        if (d2h_pct > 40) {
            std::cout << "  ⚠ D2H transfer is a bottleneck (" << std::fixed 
                      << std::setprecision(1) << d2h_pct << "%)\n"
                      << "    - Reduce output data size or process on GPU\n";
        }
        if (neon_pct > 50) {
            std::cout << "  ⚠ CPU preprocessing dominates (" << std::fixed 
                      << std::setprecision(1) << neon_pct << "%)\n"
                      << "    - Move more filtering to GPU\n";
        }
        if (cuda_pct > 60) {
            std::cout << "  ✓ GPU is well utilized (" << std::fixed 
                      << std::setprecision(1) << cuda_pct << "%)\n";
        }
    }
    
    std::cout << "\n" << std::string(80, '=') << "\n";
    std::cout << "Benchmark Complete!\n";
    std::cout << std::string(80, '=') << "\n\n";
    
    return 0;
}