// SPDX-License-Identifier: LicenseRef-MITNC-1.1
// Copyright (c) 2026 DistantHill
//
// Clean-room, zero-dependency, header-only C++20 2-DOF roll/pitch gravity-alignment
// helper derived purely from SO(3) / unit-quaternion geometry:
//   body accel window mean -> gravity unit vector -> minimal-arc rotation to [0, 0, 1].
//
// Status notice: Python floor_reasoner/ remains the live supervisor; cpp/floor_core/
// is a clean-room reference and accelerator library.

#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <deque>
#include <vector>

namespace floor_core {

using Vec3 = std::array<double, 3>;
using Mat3 = std::array<std::array<double, 3>, 3>;

// Quaternion stored in [x, y, z, w] order.
struct Quat {
    double x = 0.0;
    double y = 0.0;
    double z = 0.0;
    double w = 1.0;
};

inline bool is_finite_vec3(const Vec3& v) noexcept {
    return std::isfinite(v[0]) && std::isfinite(v[1]) && std::isfinite(v[2]);
}

inline double vec3_dot(const Vec3& a, const Vec3& b) noexcept {
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
}

inline Vec3 vec3_cross(const Vec3& a, const Vec3& b) noexcept {
    return {
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    };
}

inline double vec3_norm(const Vec3& v) noexcept {
    return std::sqrt(vec3_dot(v, v));
}

inline Vec3 vec3_sub(const Vec3& a, const Vec3& b) noexcept {
    return {a[0] - b[0], a[1] - b[1], a[2] - b[2]};
}

inline Quat quat_normalize(const Quat& q) noexcept {
    const double n = std::sqrt(q.x * q.x + q.y * q.y + q.z * q.z + q.w * q.w);
    if (n <= 1e-12 || !std::isfinite(n)) {
        return {0.0, 0.0, 0.0, 1.0};
    }
    return {q.x / n, q.y / n, q.z / n, q.w / n};
}

inline Mat3 quat_to_mat3(const Quat& q_in) noexcept {
    const Quat q = quat_normalize(q_in);
    const double x = q.x;
    const double y = q.y;
    const double z = q.z;
    const double w = q.w;
    return {{
        {{1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - z * w), 2.0 * (x * z + y * w)}},
        {{2.0 * (x * y + z * w), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - x * w)}},
        {{2.0 * (x * z - y * w), 2.0 * (y * z + x * w), 1.0 - 2.0 * (x * x + y * y)}},
    }};
}

inline Vec3 mat3_mul_vec3(const Mat3& m, const Vec3& v) noexcept {
    return {
        m[0][0] * v[0] + m[0][1] * v[1] + m[0][2] * v[2],
        m[1][0] * v[0] + m[1][1] * v[1] + m[1][2] * v[2],
        m[2][0] * v[0] + m[2][1] * v[1] + m[2][2] * v[2],
    };
}

inline Mat3 mat3_mul(const Mat3& a, const Mat3& b) noexcept {
    Mat3 out{};
    for (std::size_t i = 0; i < 3; ++i) {
        for (std::size_t j = 0; j < 3; ++j) {
            out[i][j] = a[i][0] * b[0][j] + a[i][1] * b[1][j] + a[i][2] * b[2][j];
        }
    }
    return out;
}

inline Vec3 quat_rotate_vec3(const Quat& q, const Vec3& v) noexcept {
    return mat3_mul_vec3(quat_to_mat3(q), v);
}

// Construct 2-DOF leveling rotation R = Ry(pitch) * Rx(roll) mapping body gravity
// vector [-sin(p), sin(r)*cos(p), cos(r)*cos(p)] onto world up [0, 0, 1].
inline Mat3 level_rot_from_roll_pitch(double roll_rad, double pitch_rad) noexcept {
    const double cr = std::cos(roll_rad);
    const double sr = std::sin(roll_rad);
    const double cp = std::cos(pitch_rad);
    const double sp = std::sin(pitch_rad);
    const Mat3 rx = {{
        {{1.0, 0.0, 0.0}},
        {{0.0, cr, -sr}},
        {{0.0, sr, cr}},
    }};
    const Mat3 ry = {{
        {{cp, 0.0, sp}},
        {{0.0, 1.0, 0.0}},
        {{-sp, 0.0, cp}},
    }};
    return mat3_mul(ry, rx);
}

struct GravityAlignConfig {
    std::size_t min_samples = 1;
    double min_accel_norm = 1e-3;
    double singularity_eps = 1e-6;
    double max_norm_std = 0.0;  // Disabled when <= 0
};

struct GravityLevelResult {
    bool valid = false;
    bool near_singular = false;
    std::size_t sample_count = 0;
    Vec3 accel_mean = {0.0, 0.0, 0.0};
    double accel_norm = 0.0;
    double accel_norm_std = 0.0;
    Vec3 gravity_unit = {0.0, 0.0, 1.0};
    Quat q_align = {0.0, 0.0, 0.0, 1.0};
    Mat3 R_align = {{{{1.0, 0.0, 0.0}}, {{0.0, 1.0, 0.0}}, {{0.0, 0.0, 1.0}}}};
    double roll_rad = 0.0;
    double pitch_rad = 0.0;
    double tilt_angle_rad = 0.0;
    double residual_norm = 0.0;
};

// Compute minimal-arc quaternion rotating gravity unit vector g_hat onto [0, 0, 1].
// Uses a deterministic 180-degree rotation about the X axis when g_hat is nearly
// antiparallel to [0, 0, 1].
inline GravityLevelResult gravity_level_from_mean(
    const Vec3& accel_mean,
    double accel_norm_std = 0.0,
    std::size_t sample_count = 1,
    const GravityAlignConfig& cfg = {}) noexcept {
    GravityLevelResult out;
    out.sample_count = sample_count;
    out.accel_mean = accel_mean;
    out.accel_norm_std = accel_norm_std;

    if (!is_finite_vec3(accel_mean) || !std::isfinite(accel_norm_std)) {
        return out;
    }
    const double n = vec3_norm(accel_mean);
    out.accel_norm = n;
    if (!std::isfinite(n) || n < cfg.min_accel_norm) {
        return out;
    }
    if (cfg.max_norm_std > 0.0 && accel_norm_std > cfg.max_norm_std) {
        return out;
    }

    const Vec3 g_hat = {accel_mean[0] / n, accel_mean[1] / n, accel_mean[2] / n};
    const Vec3 z_axis = {0.0, 0.0, 1.0};
    const double c = std::clamp(vec3_dot(g_hat, z_axis), -1.0, 1.0);

    Quat q;
    if (c > 1.0 - cfg.singularity_eps) {
        q = {0.0, 0.0, 0.0, 1.0};
        out.near_singular = false;
    } else if (c < -1.0 + cfg.singularity_eps) {
        // Antiparallel singularity: deterministic half-turn around body X axis.
        q = {1.0, 0.0, 0.0, 0.0};
        out.near_singular = true;
    } else {
        const Vec3 k = vec3_cross(g_hat, z_axis);
        q = quat_normalize({k[0], k[1], k[2], 1.0 + c});
        out.near_singular = false;
    }

    const Mat3 r_align = quat_to_mat3(q);
    const Vec3 leveled = mat3_mul_vec3(r_align, g_hat);

    out.valid = true;
    out.gravity_unit = g_hat;
    out.q_align = q;
    out.R_align = r_align;
    out.roll_rad = std::atan2(g_hat[1], g_hat[2]);
    out.pitch_rad = std::atan2(-g_hat[0], std::hypot(g_hat[1], g_hat[2]));
    out.tilt_angle_rad = std::acos(c);
    out.residual_norm = vec3_norm(vec3_sub(leveled, z_axis));
    return out;
}

// Compute 2-DOF gravity-alignment rotation from a batch of body-frame accelerometer samples.
// Rejects the batch (valid == false) if fewer than min_samples are present or any sample is non-finite.
inline GravityLevelResult estimate_gravity_alignment(
    const std::vector<Vec3>& accel_samples, const GravityAlignConfig& cfg = {}) noexcept {
    GravityLevelResult out;
    const std::size_t n = accel_samples.size();
    out.sample_count = n;
    if (n == 0 || n < cfg.min_samples) {
        return out;
    }

    Vec3 sum = {0.0, 0.0, 0.0};
    double norm_sum = 0.0;
    for (const Vec3& a : accel_samples) {
        if (!is_finite_vec3(a)) {
            return out;
        }
        sum[0] += a[0];
        sum[1] += a[1];
        sum[2] += a[2];
        norm_sum += vec3_norm(a);
    }

    const double inv_n = 1.0 / static_cast<double>(n);
    const Vec3 mean = {sum[0] * inv_n, sum[1] * inv_n, sum[2] * inv_n};
    const double norm_mean = norm_sum * inv_n;
    double sq = 0.0;
    for (const Vec3& a : accel_samples) {
        const double d = vec3_norm(a) - norm_mean;
        sq += d * d;
    }
    const double norm_std = std::sqrt(std::max(0.0, sq * inv_n));
    return gravity_level_from_mean(mean, norm_std, n, cfg);
}

// Bounded sliding-window accelerometer gravity-alignment estimator.
// Non-finite samples are ignored on push().
class GravityWindowEstimator {
public:
    explicit GravityWindowEstimator(std::size_t window_size = 50, GravityAlignConfig cfg = {})
        : window_size_(std::max<std::size_t>(1, window_size)), cfg_(cfg) {}

    bool push(const Vec3& accel_body) {
        if (!is_finite_vec3(accel_body)) {
            return false;
        }
        if (window_.size() >= window_size_) {
            window_.pop_front();
        }
        window_.push_back(accel_body);
        return true;
    }

    void reset() noexcept { window_.clear(); }
    std::size_t size() const noexcept { return window_.size(); }
    bool ready() const noexcept { return window_.size() >= cfg_.min_samples; }

    GravityLevelResult estimate() const {
        std::vector<Vec3> batch(window_.begin(), window_.end());
        return estimate_gravity_alignment(batch, cfg_);
    }

private:
    std::size_t window_size_;
    GravityAlignConfig cfg_;
    std::deque<Vec3> window_;
};

}  // namespace floor_core
