// SPDX-License-Identifier: LicenseRef-MITNC-1.1
// Copyright (c) 2026 DistantHill
//
// Clean-room, zero-dependency, header-only C++20 low-pass filtered vertical-velocity
// variance elevator ride FSM. Implemented strictly from first-principles kinematics
// and the project's own Python specification in floor_reasoner/elevator_vz_fsm.py.
//
// Status notice: Python floor_reasoner/ remains the live supervisor; cpp/floor_core/
// is a clean-room reference and accelerator library.

#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <deque>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace floor_core {

constexpr double kGravityMps2 = 9.81;

enum class FsmPhase {
    IDLE,
    ACCEL,
    CONST,
    DECEL,
    STOP_CHECK,
};

inline std::string_view to_string(FsmPhase p) noexcept {
    switch (p) {
        case FsmPhase::IDLE: return "IDLE";
        case FsmPhase::ACCEL: return "ACCEL";
        case FsmPhase::CONST: return "CONST";
        case FsmPhase::DECEL: return "DECEL";
        case FsmPhase::STOP_CHECK: return "STOP_CHECK";
    }
    return "IDLE";
}

// High-level semantic mapping of internal kinematics phases:
//   CRUISE      <-> IDLE (no active elevator vertical ride)
//   RIDE_UP     <-> ACCEL / CONST / DECEL with upward ride velocity
//   RIDE_DOWN   <-> ACCEL / CONST / DECEL with downward ride velocity
//   EXIT_SETTLE <-> STOP_CHECK (holding low variance before stop confirmation)
enum class SemanticRideState {
    CRUISE,
    RIDE_UP,
    RIDE_DOWN,
    EXIT_SETTLE,
};

inline std::string_view to_string(SemanticRideState s) noexcept {
    switch (s) {
        case SemanticRideState::CRUISE: return "CRUISE";
        case SemanticRideState::RIDE_UP: return "RIDE_UP";
        case SemanticRideState::RIDE_DOWN: return "RIDE_DOWN";
        case SemanticRideState::EXIT_SETTLE: return "EXIT_SETTLE";
    }
    return "CRUISE";
}

namespace detail_vz {

using Vec3d = std::array<double, 3>;
using Mat3d = std::array<std::array<double, 3>, 3>;

inline bool all_finite(const Vec3d& v) noexcept {
    return std::isfinite(v[0]) && std::isfinite(v[1]) && std::isfinite(v[2]);
}

inline double vec_norm(const Vec3d& v) noexcept {
    return std::sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2]);
}

inline double vec_dot(const Vec3d& a, const Vec3d& b) noexcept {
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
}

inline double median_value(std::vector<double>& vals) {
    const std::size_t n = vals.size();
    std::sort(vals.begin(), vals.end());
    if ((n % 2U) == 1U) {
        return vals[n / 2U];
    }
    return 0.5 * (vals[n / 2U - 1U] + vals[n / 2U]);
}

inline double population_std(const std::vector<double>& vals) noexcept {
    const std::size_t n = vals.size();
    if (n == 0) {
        return 0.0;
    }
    double sum = 0.0;
    for (double v : vals) {
        sum += v;
    }
    const double mean = sum / static_cast<double>(n);
    double sq = 0.0;
    for (double v : vals) {
        const double d = v - mean;
        sq += d * d;
    }
    return std::sqrt(std::max(0.0, sq / static_cast<double>(n)));
}

inline Mat3d quat_xyzw_to_rot_matrix(const std::array<double, 4>& q) noexcept {
    double qx = q[0];
    double qy = q[1];
    double qz = q[2];
    double qw = q[3];
    const double n = std::sqrt(qx * qx + qy * qy + qz * qz + qw * qw);
    if (n < 1e-9 || !std::isfinite(n)) {
        return {{{{1.0, 0.0, 0.0}}, {{0.0, 1.0, 0.0}}, {{0.0, 0.0, 1.0}}}};
    }
    qx /= n;
    qy /= n;
    qz /= n;
    qw /= n;
    return {{
        {{1.0 - 2.0 * (qy * qy + qz * qz), 2.0 * (qx * qy - qz * qw),
          2.0 * (qx * qz + qy * qw)}},
        {{2.0 * (qx * qy + qz * qw), 1.0 - 2.0 * (qx * qx + qz * qz),
          2.0 * (qy * qz - qx * qw)}},
        {{2.0 * (qx * qz - qy * qw), 2.0 * (qy * qz + qx * qw),
          1.0 - 2.0 * (qx * qx + qy * qy)}},
    }};
}

}  // namespace detail_vz

// O(1) amortized sliding-window variance tracker over vertical velocity v_z.
class WindowVariance {
public:
    explicit WindowVariance(double window_s = 0.60, int min_samples = 12)
        : window_s_(window_s), min_samples_(min_samples) {}

    double update(double stamp_s, double value) {
        buf_.emplace_back(stamp_s, value);
        sum_ += value;
        sq_sum_ += value * value;
        const double cutoff = stamp_s - window_s_;
        while (buf_.size() > 2U && buf_.front().first < cutoff) {
            const double old = buf_.front().second;
            buf_.pop_front();
            sum_ -= old;
            sq_sum_ -= old * old;
        }
        const std::size_t n = buf_.size();
        if (static_cast<int>(n) < min_samples_) {
            return 0.0;
        }
        const double inv_n = 1.0 / static_cast<double>(n);
        const double mean = sum_ * inv_n;
        const double var = (sq_sum_ * inv_n) - (mean * mean);
        return std::max(0.0, var);
    }

    void clear() noexcept {
        buf_.clear();
        sum_ = 0.0;
        sq_sum_ = 0.0;
    }

private:
    double window_s_;
    int min_samples_;
    std::deque<std::pair<double, double>> buf_;
    double sum_ = 0.0;
    double sq_sum_ = 0.0;
};

struct ElevatorFsmEvent {
    std::string event;   // "ELEVATOR_MOVING", "ELEVATOR_STOPPED", or "CABIN_EXITED_IDLE"
    std::string phase;   // "ACCEL" for ELEVATOR_MOVING
    std::string reason;  // "stop_check_hold" or "cabin_exit_finalize"
    std::string dir;     // "UP" or "DOWN"
    double stamp_s = 0.0;
    double vz_m_s = 0.0;
    double vz_var = 0.0;
    double ride_duration_s = 0.0;
    double raw_dz_m = 0.0;
    double zupt_dz_m = 0.0;
    double estimated_dz_m = 0.0;
    double v_peak_m_s = 0.0;
    double v_end_drift_m_s = 0.0;
    double ride_dyaw_rad = 0.0;
    double confidence = 0.0;
};

struct ElevatorFsmConfig {
    double tau_lpf_s = 0.16;
    bool enable_lpf = true;
    double var_window_s = 0.70;
    double vel_thresh_m_s = 0.20;
    double stop_vel_protect_m_s = 0.55;
    double var_high = 0.0030;
    double var_low = 0.0020;
    double stop_hold_s = 1.50;
    double min_ride_dur_s = 2.50;
    double waiting_az_thresh = 0.16;
    double waiting_vz_thresh = 0.22;
    std::optional<bool> acc_in_g = std::nullopt;  // nullopt => auto-detect g vs m/s^2
    double g_norm_m_s2 = kGravityMps2;
    double az_clip_m_s2 = 4.0;
    double wz_quiet_thresh = 0.35;
};

// Gravity-aligned 1D vertical-velocity variance FSM with waiting-ZUPT & endpoint ZUPT.
class VzVarianceElevatorFSM {
public:
    explicit VzVarianceElevatorFSM(ElevatorFsmConfig cfg)
        : cfg_(cfg),
          auto_scale_(cfg.acc_in_g.has_value()
                          ? std::optional<double>(*cfg.acc_in_g ? cfg.g_norm_m_s2 : 1.0)
                          : std::nullopt),
          var_tracker_(cfg.var_window_s, 10) {}

    VzVarianceElevatorFSM() : VzVarianceElevatorFSM(ElevatorFsmConfig{}) {}

    void reset_ride_state() noexcept {
        phase_ = FsmPhase::IDLE;
        vz_est_ = 0.0;
        vz_var_ = 0.0;
        var_tracker_.clear();
        stop_hold_elapsed_s_ = 0.0;
        accel_start_s_.reset();
        decel_peak_v_ = 0.0;
        ride_buf_.clear();
        ride_dyaw_rad_ = 0.0;
    }

    std::optional<ElevatorFsmEvent> update(
        double stamp_s,
        const std::array<double, 3>& accel_xyz,
        const std::array<double, 3>& gyro_xyz,
        bool in_cabin,
        std::optional<std::array<double, 4>> odom_quat_xyzw = std::nullopt) {
        if (!last_stamp_s_.has_value()) {
            last_stamp_s_ = stamp_s;
            return std::nullopt;
        }
        const double dt = stamp_s - *last_stamp_s_;
        last_stamp_s_ = stamp_s;
        if (!std::isfinite(dt) || dt <= 0.0 || dt > 0.25) {
            return std::nullopt;
        }
        if (!detail_vz::all_finite(accel_xyz) || !detail_vz::all_finite(gyro_xyz)) {
            return std::nullopt;
        }
        if (odom_quat_xyzw.has_value()) {
            for (double qv : *odom_quat_xyzw) {
                if (!std::isfinite(qv)) {
                    odom_quat_xyzw.reset();
                    break;
                }
            }
        }

        const detail_vz::Vec3d a = scale_accel(accel_xyz);
        const double a_norm = detail_vz::vec_norm(a);
        const double w_norm = detail_vz::vec_norm(gyro_xyz);
        last_accel_norm_mps2_ = a_norm;

        // Smooth gyro vector over the same moving-average window so high-frequency
        // chassis vibration does not suppress IDLE -> ACCEL transitions.
        double w_eff_norm = w_norm;
        if (cfg_.enable_lpf && cfg_.tau_lpf_s > 0.0) {
            const double win_cut_w = stamp_s - std::max(0.08, cfg_.tau_lpf_s);
            raw_w_ma_buf_.emplace_back(stamp_s, gyro_xyz);
            while (raw_w_ma_buf_.size() > 1U && raw_w_ma_buf_.front().first < win_cut_w) {
                raw_w_ma_buf_.pop_front();
            }
            detail_vz::Vec3d w_sum = {0.0, 0.0, 0.0};
            for (const auto& [ts_item, w_item] : raw_w_ma_buf_) {
                (void)ts_item;
                w_sum[0] += w_item[0];
                w_sum[1] += w_item[1];
                w_sum[2] += w_item[2];
            }
            const double inv_nw = 1.0 / static_cast<double>(raw_w_ma_buf_.size());
            const detail_vz::Vec3d w_mean = {w_sum[0] * inv_nw, w_sum[1] * inv_nw,
                                             w_sum[2] * inv_nw};
            w_eff_norm = detail_vz::vec_norm(w_mean);
        }
        w_ma_norm_ = w_eff_norm;

        // Fresh cabin entry resets filter buffers while keeping a healthy in-cabin gravity vector.
        if (!in_cabin_prev_ && in_cabin) {
            in_cabin_prev_ = true;
            const bool keep_g =
                g_vec_.has_value() && g_vec_in_cabin_ &&
                std::abs(detail_vz::vec_norm(*g_vec_) - cfg_.g_norm_m_s2) <= 0.22;
            if (!keep_g) {
                g_vec_.reset();
                g_hat_.reset();
                g_vec_in_cabin_ = false;
            }
            g_init_buf_.clear();
            raw_az_ma_buf_.clear();
            raw_w_ma_buf_.clear();
            waiting_pre_buf_.clear();
            az_lpf_ = 0.0;
            az_bias_est_ = 0.0;
            reset_ride_state();
        }

        // Update gravity estimate strictly inside cabin while IDLE and stationary.
        if (in_cabin && phase_ == FsmPhase::IDLE) {
            if (w_eff_norm >= 0.25) {
                if (!g_vec_.has_value()) {
                    g_init_buf_.clear();
                }
            } else if (w_eff_norm < 0.15 && std::abs(a_norm - cfg_.g_norm_m_s2) < 0.35 &&
                       (!g_vec_.has_value() || std::abs(az_lpf_) < 0.14)) {
                try_update_gravity(stamp_s, dt, a, 0.45, true);
            } else if (!g_vec_.has_value() && w_eff_norm < 0.25 &&
                       std::abs(a_norm - cfg_.g_norm_m_s2) < 1.5) {
                try_update_gravity(stamp_s, dt, a, 1.20, false);
            }
        }

        // Gravity-aligned dynamic vertical acceleration a_z [m/s^2].
        double az_raw = 0.0;
        if (odom_quat_xyzw.has_value()) {
            const detail_vz::Mat3d r_wb = detail_vz::quat_xyzw_to_rot_matrix(*odom_quat_xyzw);
            az_raw = (r_wb[2][0] * a[0] + r_wb[2][1] * a[1] + r_wb[2][2] * a[2]) -
                     cfg_.g_norm_m_s2;
        } else if (g_vec_.has_value() && g_hat_.has_value()) {
            const detail_vz::Vec3d da = {a[0] - (*g_vec_)[0], a[1] - (*g_vec_)[1],
                                         a[2] - (*g_vec_)[2]};
            az_raw = detail_vz::vec_dot(da, *g_hat_);
        } else {
            return std::nullopt;
        }

        // Outlier-clamped moving-average LPF on dynamic vertical acceleration.
        if (cfg_.enable_lpf && cfg_.tau_lpf_s > 0.0) {
            raw_az_ma_buf_.emplace_back(stamp_s, std::clamp(az_raw, -12.0, 12.0));
            const double win_cut = stamp_s - std::max(0.08, cfg_.tau_lpf_s);
            while (raw_az_ma_buf_.size() > 1U && raw_az_ma_buf_.front().first < win_cut) {
                raw_az_ma_buf_.pop_front();
            }
            double sum_az = 0.0;
            for (const auto& [ts_item, az_item] : raw_az_ma_buf_) {
                (void)ts_item;
                sum_az += az_item;
            }
            const double az_ma = sum_az / static_cast<double>(raw_az_ma_buf_.size());
            az_lpf_ = std::clamp(az_ma, -cfg_.az_clip_m_s2, cfg_.az_clip_m_s2);
        } else {
            az_lpf_ = std::clamp(az_raw, -cfg_.az_clip_m_s2, cfg_.az_clip_m_s2);
        }

        // Detect cabin exit while riding or waiting.
        if (in_cabin_prev_ && !in_cabin) {
            std::optional<ElevatorFsmEvent> ev_out;
            if (phase_ != FsmPhase::IDLE && !ride_buf_.empty()) {
                ev_out = finalize_ride(stamp_s, "cabin_exit_finalize");
            } else {
                reset_ride_state();
                ElevatorFsmEvent ev;
                ev.event = "CABIN_EXITED_IDLE";
                ev.stamp_s = stamp_s;
                ev_out = ev;
            }
            in_cabin_prev_ = false;
            return ev_out;
        }
        in_cabin_prev_ = in_cabin;

        if (!in_cabin) {
            vz_est_ = 0.0;
            vz_var_ = 0.0;
            var_tracker_.clear();
            waiting_pre_buf_.clear();
            return std::nullopt;
        }

        // Bias-compensated vertical acceleration integration.
        const double az_eff = az_lpf_ - az_bias_est_;
        if (waiting_pre_buf_.size() >= 2000U) {
            waiting_pre_buf_.pop_front();
        }
        waiting_pre_buf_.emplace_back(stamp_s, az_eff);

        vz_est_ += az_eff * dt;
        if (g_hat_.has_value() && phase_ != FsmPhase::IDLE) {
            ride_dyaw_rad_ += detail_vz::vec_dot(gyro_xyz, *g_hat_) * dt;
        }

        // Waiting-ZUPT velocity drift clamp in IDLE (rate-independent).
        if (phase_ == FsmPhase::IDLE && w_ma_norm_ < cfg_.wz_quiet_thresh &&
            std::abs(az_lpf_) < std::min(cfg_.waiting_az_thresh, 0.12) &&
            std::abs(vz_est_) < cfg_.waiting_vz_thresh) {
            const double alpha_b = std::min(0.02, dt / 15.0);
            az_bias_est_ =
                std::clamp((1.0 - alpha_b) * az_bias_est_ + alpha_b * az_lpf_, -0.15, 0.15);
            vz_est_ *= std::exp(-dt / 0.08);
        }

        vz_var_ = var_tracker_.update(stamp_s, vz_est_);
        const double abs_v = std::abs(vz_est_);

        if (phase_ != FsmPhase::IDLE) {
            ride_buf_.emplace_back(stamp_s, az_eff);
        }

        // Explicit phase FSM: IDLE -> ACCEL -> CONST -> DECEL -> STOP_CHECK -> STOPPED.
        if (phase_ == FsmPhase::IDLE) {
            if (w_ma_norm_ >= cfg_.wz_quiet_thresh) {
                vz_est_ *= std::exp(-dt / 0.04);
                waiting_pre_buf_.clear();
                return std::nullopt;
            }
            if (abs_v > cfg_.vel_thresh_m_s && vz_var_ > cfg_.var_high) {
                phase_ = FsmPhase::ACCEL;
                accel_start_s_ = stamp_s;
                decel_peak_v_ = abs_v;
                ride_dir_up_ = (vz_est_ > 0.0);
                ride_buf_.clear();
                for (const auto& item : waiting_pre_buf_) {
                    if ((stamp_s - item.first) <= 1.80) {
                        ride_buf_.push_back(item);
                    }
                }
                if (ride_buf_.empty()) {
                    ride_buf_.emplace_back(stamp_s, az_eff);
                }
                ride_dyaw_rad_ = 0.0;
                ElevatorFsmEvent ev;
                ev.event = "ELEVATOR_MOVING";
                ev.phase = "ACCEL";
                ev.dir = ride_dir_up_ ? "UP" : "DOWN";
                ev.vz_m_s = vz_est_;
                ev.vz_var = vz_var_;
                ev.stamp_s = stamp_s;
                return ev;
            }
        } else if (phase_ == FsmPhase::ACCEL) {
            decel_peak_v_ = std::max(decel_peak_v_, abs_v);
            if (abs_v > cfg_.vel_thresh_m_s && vz_var_ < cfg_.var_low) {
                phase_ = FsmPhase::CONST;
            } else if (accel_start_s_.has_value() && (stamp_s - *accel_start_s_) > 1.0 &&
                       abs_v < 0.78 * decel_peak_v_) {
                phase_ = FsmPhase::DECEL;
            } else if (accel_start_s_.has_value() && (stamp_s - *accel_start_s_) > 1.2 &&
                       vz_var_ < cfg_.var_low && abs_v <= cfg_.vel_thresh_m_s) {
                reset_ride_state();
            }
        } else if (phase_ == FsmPhase::CONST) {
            decel_peak_v_ = std::max(decel_peak_v_, abs_v);
            if (vz_var_ > cfg_.var_high) {
                phase_ = FsmPhase::DECEL;
            }
        } else if (phase_ == FsmPhase::DECEL) {
            if (vz_var_ < cfg_.var_low && abs_v < cfg_.stop_vel_protect_m_s) {
                phase_ = FsmPhase::STOP_CHECK;
                stop_hold_elapsed_s_ = 0.0;
            }
        } else if (phase_ == FsmPhase::STOP_CHECK) {
            if (vz_var_ < cfg_.var_low && abs_v < cfg_.stop_vel_protect_m_s) {
                stop_hold_elapsed_s_ += dt;
                if (stop_hold_elapsed_s_ >= cfg_.stop_hold_s) {
                    return finalize_ride(stamp_s, "stop_check_hold");
                }
            } else {
                phase_ = (abs_v < cfg_.stop_vel_protect_m_s) ? FsmPhase::DECEL : FsmPhase::ACCEL;
                stop_hold_elapsed_s_ = 0.0;
            }
        }

        return std::nullopt;
    }

    FsmPhase phase() const noexcept { return phase_; }

    SemanticRideState semantic_state() const noexcept {
        switch (phase_) {
            case FsmPhase::IDLE: return SemanticRideState::CRUISE;
            case FsmPhase::ACCEL:
            case FsmPhase::CONST:
            case FsmPhase::DECEL:
                return ride_dir_up_ ? SemanticRideState::RIDE_UP : SemanticRideState::RIDE_DOWN;
            case FsmPhase::STOP_CHECK: return SemanticRideState::EXIT_SETTLE;
        }
        return SemanticRideState::CRUISE;
    }

    double az_lpf() const noexcept { return az_lpf_; }
    double vz_est() const noexcept { return vz_est_; }
    double vz_var() const noexcept { return vz_var_; }
    double az_bias_est() const noexcept { return az_bias_est_; }
    double last_accel_norm_mps2() const noexcept { return last_accel_norm_mps2_; }
    int rides_completed() const noexcept { return rides_completed_; }
    const std::optional<ElevatorFsmEvent>& last_ride() const noexcept { return last_ride_; }
    const std::optional<std::array<double, 3>>& g_vec() const noexcept { return g_vec_; }

private:
    detail_vz::Vec3d scale_accel(const detail_vz::Vec3d& acc_raw) {
        if (auto_scale_.has_value()) {
            const double s = *auto_scale_;
            return {acc_raw[0] * s, acc_raw[1] * s, acc_raw[2] * s};
        }
        const double an = detail_vz::vec_norm(acc_raw);
        if (std::isfinite(an) && an > 0.1) {
            if (norm_probe_buf_.size() >= 40U) {
                norm_probe_buf_.pop_front();
            }
            norm_probe_buf_.push_back(an);
        }
        if (norm_probe_buf_.size() >= 15U) {
            std::vector<double> tmp(norm_probe_buf_.begin(), norm_probe_buf_.end());
            const double med = detail_vz::median_value(tmp);
            auto_scale_ = (med > 0.5 && med < 1.5) ? cfg_.g_norm_m_s2 : 1.0;
            const double s = *auto_scale_;
            return {acc_raw[0] * s, acc_raw[1] * s, acc_raw[2] * s};
        }
        const double s = (an > 0.5 && an < 1.5) ? cfg_.g_norm_m_s2 : 1.0;
        return {acc_raw[0] * s, acc_raw[1] * s, acc_raw[2] * s};
    }

    void try_update_gravity(
        double stamp_s, double dt, const detail_vz::Vec3d& a, double max_std, bool allow_ema) {
        if (g_init_buf_.size() >= 400U) {
            g_init_buf_.pop_front();
        }
        g_init_buf_.emplace_back(stamp_s, a);
        while (!g_init_buf_.empty() && (stamp_s - g_init_buf_.front().first) > 0.80) {
            g_init_buf_.pop_front();
        }
        if (g_init_buf_.size() < 15U || (stamp_s - g_init_buf_.front().first) < 0.40) {
            return;
        }
        const std::size_t n = g_init_buf_.size();
        std::vector<double> xs;
        std::vector<double> ys;
        std::vector<double> zs;
        std::vector<double> norms;
        xs.reserve(n);
        ys.reserve(n);
        zs.reserve(n);
        norms.reserve(n);
        for (const auto& [ts_item, v] : g_init_buf_) {
            (void)ts_item;
            xs.push_back(v[0]);
            ys.push_back(v[1]);
            zs.push_back(v[2]);
            norms.push_back(detail_vz::vec_norm(v));
        }
        const detail_vz::Vec3d g_med = {detail_vz::median_value(xs), detail_vz::median_value(ys),
                                        detail_vz::median_value(zs)};
        const double gn = detail_vz::vec_norm(g_med);
        if (std::abs(gn - cfg_.g_norm_m_s2) <= 0.35 &&
            detail_vz::population_std(norms) <= max_std) {
            if (!g_vec_.has_value()) {
                g_vec_ = g_med;
                g_vec_in_cabin_ = true;
                raw_az_ma_buf_.clear();
                waiting_pre_buf_.clear();
            } else if (allow_ema) {
                const double alpha_g = std::min(0.05, dt / 10.0);
                g_vec_ = {
                    (1.0 - alpha_g) * (*g_vec_)[0] + alpha_g * g_med[0],
                    (1.0 - alpha_g) * (*g_vec_)[1] + alpha_g * g_med[1],
                    (1.0 - alpha_g) * (*g_vec_)[2] + alpha_g * g_med[2],
                };
            }
            const double gn_cur = detail_vz::vec_norm(*g_vec_);
            if (gn_cur > 1.0) {
                g_hat_ = {(*g_vec_)[0] / gn_cur, (*g_vec_)[1] / gn_cur, (*g_vec_)[2] / gn_cur};
            }
        }
    }

    std::optional<ElevatorFsmEvent> finalize_ride(double stamp_s, std::string_view reason) {
        if (ride_buf_.size() < 15U) {
            reset_ride_state();
            return std::nullopt;
        }
        std::size_t start_idx = 0;
        while (start_idx + 10U < ride_buf_.size() && std::abs(ride_buf_[start_idx].second) < 0.05) {
            ++start_idx;
        }
        std::size_t end_idx = ride_buf_.size();
        while (end_idx > start_idx + 10U && std::abs(ride_buf_[end_idx - 1U].second) < 0.04) {
            --end_idx;
        }
        const bool use_trim = (end_idx - start_idx) >= 15U;
        const std::size_t b = use_trim ? start_idx : 0U;
        const std::size_t e = use_trim ? end_idx : ride_buf_.size();
        const std::size_t m = e - b;

        const double t0 = ride_buf_[b].first;
        const double dur_s = ride_buf_[e - 1U].first - t0;
        if (dur_s < cfg_.min_ride_dur_s) {
            reset_ride_state();
            return std::nullopt;
        }

        std::vector<double> v_raw(m, 0.0);
        for (std::size_t i = 1; i < m; ++i) {
            const double dti = ride_buf_[b + i].first - ride_buf_[b + i - 1U].first;
            v_raw[i] = v_raw[i - 1U] +
                       0.5 * (ride_buf_[b + i - 1U].second + ride_buf_[b + i].second) * dti;
        }
        double raw_dz_m = 0.0;
        for (std::size_t i = 1; i < m; ++i) {
            const double dti = ride_buf_[b + i].first - ride_buf_[b + i - 1U].first;
            raw_dz_m += 0.5 * (v_raw[i - 1U] + v_raw[i]) * dti;
        }

        const double v_end = v_raw.back();
        const double bias_slope = v_end / dur_s;
        std::vector<double> v_zupt(m, 0.0);
        double v_peak = 0.0;
        for (std::size_t i = 0; i < m; ++i) {
            v_zupt[i] = v_raw[i] - bias_slope * (ride_buf_[b + i].first - t0);
            v_peak = std::max(v_peak, std::abs(v_zupt[i]));
        }
        double zupt_dz_m = 0.0;
        for (std::size_t i = 1; i < m; ++i) {
            const double dti = ride_buf_[b + i].first - ride_buf_[b + i - 1U].first;
            zupt_dz_m += 0.5 * (v_zupt[i - 1U] + v_zupt[i]) * dti;
        }

        if (std::abs(zupt_dz_m) < 1.5 && v_peak < 0.30) {
            reset_ride_state();
            return std::nullopt;
        }

        const double drift_ratio = std::abs(v_end) / std::max(v_peak, 0.25);
        const double conf = std::clamp(1.0 - 0.55 * drift_ratio, 0.10, 0.99);
        const double dyaw = std::atan2(std::sin(ride_dyaw_rad_), std::cos(ride_dyaw_rad_));
        if (reason == "cabin_exit_finalize" && (conf < 0.35 || std::abs(dyaw) > 1.2)) {
            reset_ride_state();
            return std::nullopt;
        }

        ElevatorFsmEvent ev;
        ev.event = "ELEVATOR_STOPPED";
        ev.reason = std::string(reason);
        ev.dir = (zupt_dz_m > 0.0) ? "UP" : "DOWN";
        ev.ride_duration_s = dur_s;
        ev.raw_dz_m = raw_dz_m;
        ev.zupt_dz_m = zupt_dz_m;
        ev.estimated_dz_m = zupt_dz_m;
        ev.v_peak_m_s = v_peak;
        ev.v_end_drift_m_s = v_end;
        ev.ride_dyaw_rad = dyaw;
        ev.confidence = conf;
        ev.stamp_s = stamp_s;

        last_ride_ = ev;
        ++rides_completed_;
        reset_ride_state();
        return ev;
    }

    ElevatorFsmConfig cfg_;
    FsmPhase phase_ = FsmPhase::IDLE;
    bool ride_dir_up_ = true;
    std::optional<double> last_stamp_s_;
    std::optional<detail_vz::Vec3d> g_vec_;
    std::optional<detail_vz::Vec3d> g_hat_;
    bool g_vec_in_cabin_ = false;
    std::deque<std::pair<double, detail_vz::Vec3d>> g_init_buf_;
    std::deque<double> norm_probe_buf_;
    std::optional<double> auto_scale_;

    double az_lpf_ = 0.0;
    double vz_est_ = 0.0;
    double vz_var_ = 0.0;
    WindowVariance var_tracker_;
    double stop_hold_elapsed_s_ = 0.0;
    std::optional<double> accel_start_s_;
    double decel_peak_v_ = 0.0;
    std::vector<std::pair<double, double>> ride_buf_;
    std::deque<std::pair<double, double>> waiting_pre_buf_;
    std::deque<std::pair<double, double>> raw_az_ma_buf_;
    std::deque<std::pair<double, detail_vz::Vec3d>> raw_w_ma_buf_;
    double w_ma_norm_ = 0.0;
    double ride_dyaw_rad_ = 0.0;
    bool in_cabin_prev_ = false;
    double az_bias_est_ = 0.0;
    std::optional<ElevatorFsmEvent> last_ride_;
    int rides_completed_ = 0;
    double last_accel_norm_mps2_ = 0.0;
};

}  // namespace floor_core
