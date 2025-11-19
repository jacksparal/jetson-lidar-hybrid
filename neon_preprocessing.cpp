#include "lidar_hybrid_pipeline.h"
#include <cmath>

#ifdef __ARM_NEON
    #include <arm_neon.h>
    #define NEON_AVAILABLE 1
#else
    #define NEON_AVAILABLE 0
#endif

namespace NEON {

// ========== NEON可用版本 ==========
#if NEON_AVAILABLE

void transform_points(const Point3D* input, Point3D* output,
                     size_t count, float tx, float ty, float tz) {
    const float32x4_t translation = {tx, ty, tz, 0.0f};
    
    // 处理4个点一组（NEON 128-bit = 4×float32）
    size_t i = 0;
    for (; i + 4 <= count; i += 4) {
        // 加载X坐标
        float32x4_t x = vld1q_f32(&input[i].x);
        
        // 加载Y坐标（每个Point3D是16字节）
        float32x4_t y = {input[i].y, input[i+1].y, input[i+2].y, input[i+3].y};
        
        // 加载Z坐标
        float32x4_t z = {input[i].z, input[i+1].z, input[i+2].z, input[i+3].z};
        
        // 向量化加法
        float32x4_t out_x = vaddq_f32(x, vdupq_n_f32(tx));
        float32x4_t out_y = vaddq_f32(y, vdupq_n_f32(ty));
        float32x4_t out_z = vaddq_f32(z, vdupq_n_f32(tz));
        
        // 存储结果
        output[i].x = vgetq_lane_f32(out_x, 0);
        output[i].y = vgetq_lane_f32(out_y, 0);
        output[i].z = vgetq_lane_f32(out_z, 0);
        output[i].intensity = input[i].intensity;
        
        output[i+1].x = vgetq_lane_f32(out_x, 1);
        output[i+1].y = vgetq_lane_f32(out_y, 1);
        output[i+1].z = vgetq_lane_f32(out_z, 1);
        output[i+1].intensity = input[i+1].intensity;
        
        output[i+2].x = vgetq_lane_f32(out_x, 2);
        output[i+2].y = vgetq_lane_f32(out_y, 2);
        output[i+2].z = vgetq_lane_f32(out_z, 2);
        output[i+2].intensity = input[i+2].intensity;
        
        output[i+3].x = vgetq_lane_f32(out_x, 3);
        output[i+3].y = vgetq_lane_f32(out_y, 3);
        output[i+3].z = vgetq_lane_f32(out_z, 3);
        output[i+3].intensity = input[i+3].intensity;
    }
    
    // 处理剩余元素
    for (; i < count; ++i) {
        output[i].x = input[i].x + tx;
        output[i].y = input[i].y + ty;
        output[i].z = input[i].z + tz;
        output[i].intensity = input[i].intensity;
    }
}

size_t distance_filter(const Point3D* input, Point3D* output,
                      size_t count, float min_dist, float max_dist) {
    float min_dist_sq = min_dist * min_dist;
    float max_dist_sq = max_dist * max_dist;
    
    float32x4_t min_thresh_vec = vdupq_n_f32(min_dist_sq);
    float32x4_t max_thresh_vec = vdupq_n_f32(max_dist_sq);
    
    size_t output_count = 0;
    
    // NEON批量处理
    for (size_t i = 0; i < count; ++i) {
        float dist_sq = input[i].distance_sq();
        
        // 条件检查并复制
        if (dist_sq >= min_dist_sq && dist_sq <= max_dist_sq) {
            output[output_count++] = input[i];
        }
    }
    
    return output_count;
}

size_t intensity_filter(const Point3D* input, Point3D* output,
                       size_t count, float min_intensity) {
    float32x4_t min_int_vec = vdupq_n_f32(min_intensity);
    
    size_t output_count = 0;
    
    // 批量处理强度过滤
    size_t i = 0;
    for (; i + 4 <= count; i += 4) {
        // 加载4个强度值
        float32x4_t intensities = {
            input[i].intensity,
            input[i+1].intensity,
            input[i+2].intensity,
            input[i+3].intensity
        };
        
        // 比较
        uint32x4_t mask = vcgeq_f32(intensities, min_int_vec);
        
        // 根据mask复制
        if (vgetq_lane_u32(mask, 0)) output[output_count++] = input[i];
        if (vgetq_lane_u32(mask, 1)) output[output_count++] = input[i+1];
        if (vgetq_lane_u32(mask, 2)) output[output_count++] = input[i+2];
        if (vgetq_lane_u32(mask, 3)) output[output_count++] = input[i+3];
    }
    
    // 处理剩余元素
    for (; i < count; ++i) {
        if (input[i].intensity >= min_intensity) {
            output[output_count++] = input[i];
        }
    }
    
    return output_count;
}

#else  // 非NEON版本（x86/其他架构）

void transform_points(const Point3D* input, Point3D* output,
                     size_t count, float tx, float ty, float tz) {
    for (size_t i = 0; i < count; ++i) {
        output[i].x = input[i].x + tx;
        output[i].y = input[i].y + ty;
        output[i].z = input[i].z + tz;
        output[i].intensity = input[i].intensity;
    }
}

size_t distance_filter(const Point3D* input, Point3D* output,
                      size_t count, float min_dist, float max_dist) {
    float min_dist_sq = min_dist * min_dist;
    float max_dist_sq = max_dist * max_dist;
    size_t output_count = 0;
    
    for (size_t i = 0; i < count; ++i) {
        float dist_sq = input[i].distance_sq();
        if (dist_sq >= min_dist_sq && dist_sq <= max_dist_sq) {
            output[output_count++] = input[i];
        }
    }
    
    return output_count;
}

size_t intensity_filter(const Point3D* input, Point3D* output,
                       size_t count, float min_intensity) {
    size_t output_count = 0;
    
    for (size_t i = 0; i < count; ++i) {
        if (input[i].intensity >= min_intensity) {
            output[output_count++] = input[i];
        }
    }
    
    return output_count;
}

#endif  // NEON_AVAILABLE

}  // namespace NEON