#pragma once

#include <chrono>
#include <vector>
#include <string>
#include <iomanip>
#include <iostream>
#include <cmath>
#include <map>

/**
 * 性能分析器：记录各阶段执行时间并统计
 */
class PerformanceProfiler {
public:
    struct Stage {
        std::string name;
        std::vector<double> times_ms;  // 各次迭代耗时（毫秒）
        
        double mean() const {
            if (times_ms.empty()) return 0.0;
            double sum = 0.0;
            for (auto t : times_ms) sum += t;
            return sum / times_ms.size();
        }
        
        double stddev() const {
            if (times_ms.size() < 2) return 0.0;
            double m = mean();
            double sum_sq = 0.0;
            for (auto t : times_ms) {
                double diff = t - m;
                sum_sq += diff * diff;
            }
            return std::sqrt(sum_sq / (times_ms.size() - 1));
        }
        
        double min() const {
            return times_ms.empty() ? 0.0 : *std::min_element(times_ms.begin(), times_ms.end());
        }
        
        double max() const {
            return times_ms.empty() ? 0.0 : *std::max_element(times_ms.begin(), times_ms.end());
        }
    };
    
    using TimePoint = std::chrono::high_resolution_clock::time_point;
    
    PerformanceProfiler() = default;
    
    // 开始计时某个阶段
    void start(const std::string& stage_name) {
        current_stage = stage_name;
        stage_start = std::chrono::high_resolution_clock::now();
    }
    
    // 结束计时
    void end() {
        auto end_time = std::chrono::high_resolution_clock::now();
        auto duration_ms = std::chrono::duration_cast<std::chrono::microseconds>(
            end_time - stage_start).count() / 1000.0;
        
        if (stages.find(current_stage) == stages.end()) {
            stages[current_stage] = Stage{current_stage, {}};
        }
        stages[current_stage].times_ms.push_back(duration_ms);
    }
    
    // 打印统计信息
    void print_summary() const {
        std::cout << "\n" << std::string(80, '=') << "\n";
        std::cout << "Performance Summary (All iterations)\n";
        std::cout << std::string(80, '=') << "\n\n";
        
        std::cout << std::left << std::setw(20) << "Stage"
                  << std::setw(12) << "Mean (ms)"
                  << std::setw(12) << "StdDev"
                  << std::setw(12) << "Min (ms)"
                  << std::setw(12) << "Max (ms)"
                  << std::setw(10) << "Samples\n";
        std::cout << std::string(80, '-') << "\n";
        
        double total_mean = 0.0;
        for (const auto& [name, stage] : stages) {
            std::cout << std::left << std::setw(20) << name
                      << std::setw(12) << std::fixed << std::setprecision(3) << stage.mean()
                      << std::setw(12) << std::fixed << std::setprecision(3) << stage.stddev()
                      << std::setw(12) << std::fixed << std::setprecision(3) << stage.min()
                      << std::setw(12) << std::fixed << std::setprecision(3) << stage.max()
                      << std::setw(10) << stage.times_ms.size() << "\n";
            total_mean += stage.mean();
        }
        
        std::cout << std::string(80, '-') << "\n";
        std::cout << std::left << std::setw(20) << "TOTAL"
                  << std::setw(12) << std::fixed << std::setprecision(3) << total_mean << "\n";
        std::cout << std::string(80, '=') << "\n\n";
    }
    
    // 打印单次迭代的时间线
    void print_timeline(int iteration = -1) const {
        if (iteration < 0) {
            // 打印最后一次迭代
            iteration = stages.begin()->second.times_ms.size() - 1;
        }
        
        std::cout << "\n>>> Timeline for Iteration " << iteration << ":\n";
        double cumulative = 0.0;
        for (const auto& [name, stage] : stages) {
            if (iteration < static_cast<int>(stage.times_ms.size())) {
                double t = stage.times_ms[iteration];
                cumulative += t;
                std::cout << "  [" << std::setw(20) << name << "] "
                          << std::fixed << std::setprecision(3) << std::setw(8) << t << " ms"
                          << " (cumulative: " << std::fixed << std::setprecision(3) 
                          << cumulative << " ms)\n";
            }
        }
    }
    
    // 获取特定阶段的统计信息
    const Stage* get_stage(const std::string& name) const {
        auto it = stages.find(name);
        return it != stages.end() ? &it->second : nullptr;
    }

private:
    std::string current_stage;
    TimePoint stage_start;
    std::map<std::string, Stage> stages;
};