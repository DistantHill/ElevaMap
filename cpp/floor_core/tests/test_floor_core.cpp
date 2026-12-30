// SPDX-License-Identifier: LicenseRef-MITNC-1.1
// Copyright (c) 2026 DistantHill
//
// Self-contained C++20 unit tests for floor_core (zero external dependencies).

#include <array>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <limits>
#include <string>
#include <vector>

#include "floor_core/elevator_vz_fsm.hpp"
#include "floor_core/gravity_level.hpp"
#include "floor_core/sprt.hpp"

namespace {

int g_checks = 0;
int g_failures = 0;

void check(bool cond, const char* expr, int line) {
    ++g_checks;
    if (!cond) {
        ++g_failures;
        std::cerr << "[FAIL] line " << line << ": " << expr << "\n";
    }
}

#define CHECK(expr) check((expr), #expr, __LINE__)

bool near(double a, double b, double tol) {
    return std::isfinite(a) && std::isfinite(b) && std::abs(a - b) <= tol;
}

// Deterministic xorshift64* + Box-Muller for reproducible noise tests.
struct Rng {
    std::uint64_t state;
    explicit Rng(std::uint64_t seed) : state(seed) {}

    double uniform01() {
        std::uint64_t x = state;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        state = x;
        const std::uint64_t v = x * 2685821657736338717ULL;
        return static_cast<double>(v >> 11) * (1.0 / 9007199254740992.0);
    }

    double normal(double mean, double stddev) {
        const double u1 = std::max(1e-12, uniform01());
        const double u2 = uniform01();
        const double z = std::sqrt(-2.0 * std::log(u1)) * std::cos(2.0 * 3.14159265358979323846 * u2);
        return mean + stddev * z;
    }
};

struct TrapezoidRide {
    std::vector<double> ts;
    std::vector<double> az;
    double gt_dz_m = 0.0;
};

TrapezoidRide synth_trapezoid_ride(
    double a_mag,
    double t_accel,
    double t_const,
    double dt = 0.005,
    double t_wait_pre = 2.5,
    double t_wait_post = 2.5,
    double direction = 1.0) {
    const std::array<std::pair<double, double>, 5> segs = {{
        {t_wait_pre, 0.0},
        {t_accel, direction * a_mag},
        {t_const, 0.0},
        {t_accel, -direction * a_mag},
        {t_wait_post, 0.0},
    }};
    TrapezoidRide out;
    double t = 100.0;
    for (const auto& [dur, a_val] : segs) {
        const int n = static_cast<int>(std::llround(dur / dt));
        for (int i = 0; i < n; ++i) {
            out.ts.push_back(t);
            out.az.push_back(a_val);
            t += dt;
        }
    }
    out.gt_dz_m = direction * a_mag * t_accel * (t_accel + t_const);
    return out;
}

void test_log_odds_sprt() {
    // Binary Wald SPRT: clamping + numerical stability + pending/locked transitions.
    floor_core::BinaryLogOddsSprt::Config bcfg;
    bcfg.alpha = 0.05;
    bcfg.beta = 0.05;
    bcfg.lr_min = 0.1;
    bcfg.lr_max = 10.0;
    bcfg.prior_prob = 0.5;
    bcfg.min_observations = 2;
    floor_core::BinaryLogOddsSprt bin(bcfg);

    CHECK(bin.decision() == floor_core::SprtDecision::PENDING);
    CHECK(near(bin.posterior_h1(), 0.5, 1e-12));

    // Extreme LR clamped to lr_max = 10.0; min_observations=2 keeps PENDING on step 1.
    auto d1 = bin.update_lr(1e12);
    CHECK(d1 == floor_core::SprtDecision::PENDING);
    CHECK(near(bin.log_odds(), std::log(10.0), 1e-12));

    // Invalid inputs ignored safely.
    bin.update_lr(0.0);
    bin.update_lr(-5.0);
    bin.update_lr(std::numeric_limits<double>::quiet_NaN());
    bin.update_lr(std::numeric_limits<double>::infinity());
    CHECK(bin.observations() == 1U);

    // Second strong observation crosses upper threshold log(0.95 / 0.05) = log(19).
    auto d2 = bin.update_lr(1e12);
    CHECK(d2 == floor_core::SprtDecision::LOCKED_H1);
    CHECK(bin.posterior_h1() > 0.95);

    // Negative trajectory converges to H0 cleanly without underflow.
    bin.reset(0.5);
    for (int i = 0; i < 40; ++i) {
        bin.update_lr(1e-9);
    }
    CHECK(bin.decision() == floor_core::SprtDecision::LOCKED_H0);
    CHECK(bin.posterior_h1() >= 0.0 && bin.posterior_h1() < 1e-12);
    CHECK(std::isfinite(bin.log_odds()));

    // Multi-hypothesis LogOddsSprt normalization + distractor resistance + veto.
    floor_core::LogOddsSprt::Config mcfg;
    mcfg.lock_posterior_thresh = 0.90;
    mcfg.min_observations = 2;
    mcfg.lr_min = 1e-3;
    mcfg.lr_max = 1e3;
    floor_core::LogOddsSprt mh(4, mcfg);
    CHECK(mh.decision() == floor_core::SprtDecision::PENDING);

    // Single observation cannot lock even with high likelihood.
    mh.update({0.01, 0.90, 0.01, 0.01});
    CHECK(mh.decision() == floor_core::SprtDecision::PENDING);
    // Conflict veto blocks lock on step 2.
    mh.update({0.01, 0.90, 0.01, 0.01}, true);
    CHECK(mh.decision() == floor_core::SprtDecision::PENDING);
    // Clearing veto locks hypothesis 1.
    mh.update({0.01, 0.90, 0.01, 0.01}, false);
    CHECK(mh.decision() == floor_core::SprtDecision::LOCKED);
    CHECK(mh.locked_index().has_value() && *mh.locked_index() == 1U);

    const auto post = mh.posteriors();
    double sum_p = 0.0;
    for (double p : post) {
        CHECK(std::isfinite(p) && p >= 0.0 && p <= 1.0);
        sum_p += p;
    }
    CHECK(near(sum_p, 1.0, 1e-12));

    // Extreme log-sum-exp numerical bounds check.
    const auto norm_huge = floor_core::normalize_log_weights({1000.0, 999.0, -1000.0});
    CHECK(near(norm_huge[0] + norm_huge[1] + norm_huge[2], 1.0, 1e-12));
    CHECK(norm_huge[0] > norm_huge[1] && norm_huge[2] == 0.0);
}

void test_sprt_floor_reasoner() {
    floor_core::FRRGrammar f_rr;
    floor_core::FFRRGrammar ff_rr;
    floor_core::PFRRGrammar p8("8");
    floor_core::PFRRGrammar pa("A");
    floor_core::ExplicitFloorGrammar exp_std(false);
    floor_core::ExplicitFloorGrammar exp_hk(true);

    CHECK(f_rr.exact_parse_floor("101") == 1);
    CHECK(f_rr.exact_parse_floor("203") == 2);
    CHECK(f_rr.exact_parse_floor("940") == 9);
    CHECK(!f_rr.exact_parse_floor("199").has_value());
    CHECK(!f_rr.exact_parse_floor("8101").has_value());
    CHECK(ff_rr.exact_parse_floor("1001") == 10);
    CHECK(ff_rr.exact_parse_floor("3540") == 35);
    CHECK(p8.exact_parse_floor("8203") == 2);
    CHECK(pa.exact_parse_floor(floor_core::normalize_sign_text("A-201")) == 2);
    CHECK(exp_std.exact_parse_floor(floor_core::normalize_sign_text("B2")) == -2);
    CHECK(exp_std.exact_parse_floor(floor_core::normalize_sign_text("\xE5\x9C\xB0\xE4\xB8\x8B\xE4\xB8\x80\xE5\xB1\x82")) == -1);
    CHECK(exp_std.exact_parse_floor(floor_core::normalize_sign_text("\xE4\xB8\x89\xE5\xB1\x82")) == 3);
    CHECK(exp_std.exact_parse_floor(floor_core::normalize_sign_text("2\xE5\xB1\x82")) == 2);
    CHECK(exp_std.exact_parse_floor("G") == 1);
    CHECK(exp_hk.exact_parse_floor("G") == 1);
    CHECK(exp_hk.exact_parse_floor("L1") == 2);

    // Cross-floor memory + directional elevator prior.
    floor_core::ReasonerConfig cfg;
    floor_core::SPRTFloorReasoner r_mem(cfg, 1, "UP", {"8101", "8102"});
    auto st0 = r_mem.get_status();
    CHECK(st0.state == "PENDING");
    CHECK(!st0.locked_floor.has_value());
    CHECK(st0.max_posterior < 0.90);
    double wrong_dir_mass = 0.0;
    for (const auto& [fl, p] : st0.floor_posterior) {
        if (fl <= 1) {
            wrong_dir_mass += p;
        }
    }
    CHECK(near(wrong_dir_mass, 0.01, 0.003));
    CHECK(st0.floor_posterior.at(2) > st0.floor_posterior.at(3));
    CHECK(st0.grammar_posterior.at("P_F_RR(8)") > 0.85);

    auto st_8a = r_mem.update("8201", std::array<double, 2>{1.5, 3.0});
    CHECK(st_8a.state == "PENDING");
    auto st_8b = r_mem.update("8202", std::array<double, 2>{1.5, 5.0});
    CHECK(st_8b.state == "LOCKED");
    CHECK(st_8b.locked_floor == 2);
    CHECK(st_8b.inferred_grammar == "P_F_RR(8)");
    CHECK(st_8b.max_posterior >= 0.95);

    // Lexical dedup & spatial displacement gate.
    floor_core::SPRTFloorReasoner r_dedup(cfg, 1, "UP");
    for (int i = 0; i < 10; ++i) {
        auto st = r_dedup.update("201", std::array<double, 2>{1.5, 2.0 + 0.02 * i});
        CHECK(st.state == "PENDING");
        CHECK(st.num_independent_signs == 1U);
    }
    auto st_flicker = r_dedup.update("207", std::array<double, 2>{1.5, 2.30});
    CHECK(st_flicker.num_independent_signs == 1U);
    CHECK(st_flicker.state == "PENDING");
    auto st_lock = r_dedup.update("202", std::array<double, 2>{1.5, 2.90});
    CHECK(st_lock.state == "LOCKED");
    CHECK(st_lock.locked_floor == 2);
    CHECK(st_lock.inferred_grammar == "F_RR");

    // Stairs Z-reset prevents stale floor lock across elevation change.
    floor_core::ReasonerConfig cfg_12;
    cfg_12.min_floor = 1;
    cfg_12.max_floor = 12;
    floor_core::SPRTFloorReasoner r_stairs(cfg_12);
    const int ep0 = r_stairs.epoch();
    r_stairs.update("3F", std::array<double, 2>{3.6, -2.1}, 0.14);
    auto ev_rst = r_stairs.notify_odom_z(4.13, false);
    CHECK(ev_rst.has_value());
    CHECK(r_stairs.epoch() > ep0);
    auto st_405 = r_stairs.update("405", std::array<double, 2>{1.9, 4.9}, 4.13);
    CHECK(st_405.state == "PENDING");
    CHECK(st_405.best_floor_estimate == 4);

    // Same-elevation explicit vs room conflict veto.
    floor_core::SPRTFloorReasoner r_veto(cfg_12);
    r_veto.update("3F", std::array<double, 2>{0.0, 0.0}, 0.0);
    auto st_veto = r_veto.update("405", std::array<double, 2>{3.0, 0.0}, 0.0);
    CHECK(st_veto.conflict_veto);
    CHECK(st_veto.state == "PENDING");
    CHECK(!st_veto.locked_floor.has_value());

    // Mid-stair PENDING_TRANSIT defers lock until settling flat.
    floor_core::SPRTFloorReasoner r_tr(cfg_12);
    auto st_m1 = r_tr.update("2F", std::array<double, 2>{0.5, 0.5}, 1.6, std::nullopt, std::nullopt, true);
    CHECK(st_m1.state == "PENDING_TRANSIT");
    auto st_m2 = r_tr.update("201", std::array<double, 2>{1.5, 1.5}, 2.4, std::nullopt, std::nullopt, true);
    CHECK(st_m2.state == "PENDING_TRANSIT");
    CHECK(!st_m2.locked_floor.has_value());
    CHECK(!r_tr.notify_odom_z(3.4, false).has_value());
    auto st_done = r_tr.get_status();
    CHECK(st_done.state == "LOCKED");
    CHECK(st_done.locked_floor == 2);

    // Non-finite odometry inputs handled cleanly without corrupting posterior.
    const double qnan = std::numeric_limits<double>::quiet_NaN();
    auto st_nan = r_dedup.update("203", std::array<double, 2>{qnan, 0.0}, qnan, qnan, qnan);
    double p_sum = 0.0;
    for (const auto& [fl, p] : st_nan.floor_posterior) {
        (void)fl;
        CHECK(std::isfinite(p));
        p_sum += p;
    }
    CHECK(near(p_sum, 1.0, 1e-12));
}

void test_elevator_vz_fsm() {
    struct RideCase {
        double direction;
        double a_mag;
        double t_accel;
        double t_const;
    };
    const std::array<RideCase, 4> cases = {{
        {1.0, 0.80, 1.5, 1.8333},
        {-1.0, 0.80, 1.5, 1.8333},
        {1.0, 0.80, 2.0, 5.5},
        {-1.0, 0.80, 2.0, 5.5},
    }};
    for (const auto& rc : cases) {
        floor_core::ElevatorFsmConfig cfg;
        cfg.enable_lpf = true;
        cfg.tau_lpf_s = 0.14;
        floor_core::VzVarianceElevatorFSM fsm(cfg);
        CHECK(fsm.semantic_state() == floor_core::SemanticRideState::CRUISE);
        const auto ride = synth_trapezoid_ride(rc.a_mag, rc.t_accel, rc.t_const, 0.005, 2.5, 2.5, rc.direction);
        bool saw_moving = false;
        bool saw_expected_ride_sem = false;
        bool saw_settle = false;
        std::optional<floor_core::ElevatorFsmEvent> stopped;
        for (std::size_t i = 0; i < ride.ts.size(); ++i) {
            const auto ev = fsm.update(ride.ts[i], {0.0, 0.0, 9.81 + ride.az[i]}, {0.0, 0.0, 0.0}, true);
            const auto sem = fsm.semantic_state();
            if (rc.direction > 0.0 && sem == floor_core::SemanticRideState::RIDE_UP) {
                saw_expected_ride_sem = true;
            }
            if (rc.direction < 0.0 && sem == floor_core::SemanticRideState::RIDE_DOWN) {
                saw_expected_ride_sem = true;
            }
            if (sem == floor_core::SemanticRideState::EXIT_SETTLE) {
                saw_settle = true;
            }
            if (ev.has_value()) {
                if (ev->event == "ELEVATOR_MOVING") {
                    saw_moving = true;
                } else if (ev->event == "ELEVATOR_STOPPED") {
                    stopped = ev;
                }
            }
        }
        CHECK(saw_moving);
        CHECK(saw_expected_ride_sem);
        CHECK(saw_settle);
        CHECK(stopped.has_value());
        if (stopped.has_value()) {
            CHECK(stopped->dir == (rc.direction > 0.0 ? "UP" : "DOWN"));
            CHECK(std::abs(stopped->zupt_dz_m - ride.gt_dz_m) < 0.35);
        }
        CHECK(fsm.semantic_state() == floor_core::SemanticRideState::CRUISE);
    }

    // False-positive guard under large zero-mean chassis vibration spikes + real ride down.
    Rng rng(2026ULL);
    floor_core::ElevatorFsmConfig vib_cfg;
    vib_cfg.enable_lpf = true;
    vib_cfg.tau_lpf_s = 0.16;
    vib_cfg.az_clip_m_s2 = 4.0;
    floor_core::VzVarianceElevatorFSM vib_fsm(vib_cfg);
    double t = 200.0;
    const double dt = 0.0025;
    const int static_n = static_cast<int>(6.0 / dt);
    for (int i = 0; i < static_n; ++i) {
        t += dt;
        const double spike = ((i % 17) == 0) ? (((i / 17) % 2 == 0) ? 30.0 : -30.0) : rng.normal(0.0, 0.8);
        const auto ev = vib_fsm.update(t, {0.0, 0.0, 9.81 + spike}, {0.0, 0.0, 0.0}, true);
        CHECK(!ev.has_value());
    }
    CHECK(vib_fsm.phase() == floor_core::FsmPhase::IDLE);
    const auto down_ride = synth_trapezoid_ride(0.75, 1.6, 1.9, dt, 2.5, 2.5, -1.0);
    std::optional<floor_core::ElevatorFsmEvent> vib_stop;
    for (std::size_t i = 0; i < down_ride.ts.size(); ++i) {
        const double spike = ((i % 23) == 0) ? (((i / 23) % 2 == 0) ? 25.0 : -25.0) : rng.normal(0.0, 0.6);
        const auto ev = vib_fsm.update(
            t + (down_ride.ts[i] - down_ride.ts[0]),
            {0.0, 0.0, 9.81 + down_ride.az[i] + spike}, {0.0, 0.0, 0.0}, true);
        if (ev.has_value() && ev->event == "ELEVATOR_STOPPED") {
            vib_stop = ev;
        }
    }
    CHECK(vib_stop.has_value());
    if (vib_stop.has_value()) {
        CHECK(vib_stop->dir == "DOWN");
        CHECK(std::abs(vib_stop->zupt_dz_m - down_ride.gt_dz_m) < 1.2);
    }

    // Door reopen without ride exits cleanly to IDLE.
    floor_core::VzVarianceElevatorFSM door_fsm;
    double td = 50.0;
    for (int i = 0; i < 800; ++i) {
        td += 0.005;
        CHECK(!door_fsm.update(td, {0.0, 0.0, 9.81}, {0.0, 0.0, 0.0}, true).has_value());
    }
    const auto ex_ev = door_fsm.update(td + 0.005, {0.0, 0.0, 9.81}, {0.0, 0.0, 0.0}, false);
    CHECK(ex_ev.has_value() && ex_ev->event == "CABIN_EXITED_IDLE");
    CHECK(door_fsm.rides_completed() == 0);

    // Non-finite inputs and large timestamp gaps are safely ignored.
    const double qnan = std::numeric_limits<double>::quiet_NaN();
    CHECK(!door_fsm.update(td + 1.0, {0.0, 0.0, 9.81}, {0.0, 0.0, 0.0}, true).has_value());
    CHECK(!door_fsm.update(td + 1.005, {qnan, 0.0, 9.81}, {0.0, 0.0, 0.0}, true).has_value());
}

void test_gravity_level() {
    // 1. Zero tilt -> identity rotation.
    const std::vector<floor_core::Vec3> flat_win(20, {0.0, 0.0, 9.81});
    const auto res_flat = floor_core::estimate_gravity_alignment(flat_win);
    CHECK(res_flat.valid);
    CHECK(!res_flat.near_singular);
    CHECK(near(res_flat.roll_rad, 0.0, 1e-12));
    CHECK(near(res_flat.pitch_rad, 0.0, 1e-12));
    CHECK(near(res_flat.tilt_angle_rad, 0.0, 1e-12));
    CHECK(near(res_flat.q_align.w, 1.0, 1e-12));
    CHECK(res_flat.residual_norm < 1e-12);

    // 2. Known roll/pitch tilt: body gravity = [-sin(p), sin(r)cos(p), cos(r)cos(p)] * g.
    const double roll_true = 0.27;
    const double pitch_true = -0.19;
    const double g = 9.81;
    const floor_core::Vec3 g_body = {
        -std::sin(pitch_true) * g,
        std::sin(roll_true) * std::cos(pitch_true) * g,
        std::cos(roll_true) * std::cos(pitch_true) * g,
    };
    const auto res_tilt = floor_core::estimate_gravity_alignment(std::vector<floor_core::Vec3>(16, g_body));
    CHECK(res_tilt.valid);
    CHECK(!res_tilt.near_singular);
    CHECK(near(res_tilt.roll_rad, roll_true, 1e-12));
    CHECK(near(res_tilt.pitch_rad, pitch_true, 1e-12));
    CHECK(res_tilt.residual_norm < 1e-12);
    const auto leveled_rp = floor_core::mat3_mul_vec3(
        floor_core::level_rot_from_roll_pitch(res_tilt.roll_rad, res_tilt.pitch_rad),
        res_tilt.gravity_unit);
    CHECK(floor_core::vec3_norm(floor_core::vec3_sub(leveled_rp, {0.0, 0.0, 1.0})) < 1e-12);

    // 3. Noisy window mean recovers tilt accurately & norm_std gate rejects excessive shake.
    Rng rng(42ULL);
    std::vector<floor_core::Vec3> noisy_win;
    noisy_win.reserve(400);
    for (int i = 0; i < 400; ++i) {
        noisy_win.push_back({
            g_body[0] + rng.normal(0.0, 0.12),
            g_body[1] + rng.normal(0.0, 0.12),
            g_body[2] + rng.normal(0.0, 0.12),
        });
    }
    floor_core::GravityAlignConfig strict_cfg;
    strict_cfg.min_samples = 20;
    strict_cfg.max_norm_std = 0.02;
    CHECK(!floor_core::estimate_gravity_alignment(noisy_win, strict_cfg).valid);

    floor_core::GravityAlignConfig ok_cfg;
    ok_cfg.min_samples = 20;
    ok_cfg.max_norm_std = 0.50;
    const auto res_noisy = floor_core::estimate_gravity_alignment(noisy_win, ok_cfg);
    CHECK(res_noisy.valid);
    CHECK(near(res_noisy.roll_rad, roll_true, 0.02));
    CHECK(near(res_noisy.pitch_rad, pitch_true, 0.02));
    CHECK(res_noisy.residual_norm < 1e-12);

    // 4. Near-singular upside-down vector [0, 0, -9.81] -> finite deterministic half-turn.
    const auto res_inv = floor_core::estimate_gravity_alignment({{0.0, 0.0, -9.81}});
    CHECK(res_inv.valid);
    CHECK(res_inv.near_singular);
    CHECK(near(res_inv.tilt_angle_rad, 3.14159265358979323846, 1e-12));
    CHECK(res_inv.residual_norm < 1e-12);

    // 5. Degenerate / invalid inputs rejected cleanly.
    CHECK(!floor_core::estimate_gravity_alignment({}).valid);
    CHECK(!floor_core::estimate_gravity_alignment({{0.0, 0.0, 0.0}}).valid);
    const double qnan = std::numeric_limits<double>::quiet_NaN();
    CHECK(!floor_core::estimate_gravity_alignment({{qnan, 0.0, 9.81}}).valid);

    // 6. Streaming window ignores non-finite samples and enforces bounded eviction.
    floor_core::GravityAlignConfig win_cfg;
    win_cfg.min_samples = 3;
    floor_core::GravityWindowEstimator est(4, win_cfg);
    CHECK(!est.push({qnan, 0.0, 9.81}));
    CHECK(est.size() == 0U);
    for (int i = 0; i < 6; ++i) {
        CHECK(est.push(g_body));
    }
    CHECK(est.size() == 4U);
    CHECK(est.ready());
    const auto res_est = est.estimate();
    CHECK(res_est.valid);
    CHECK(res_est.residual_norm < 1e-12);
}

}  // namespace

int main() {
    test_log_odds_sprt();
    test_sprt_floor_reasoner();
    test_elevator_vz_fsm();
    test_gravity_level();

    std::cout << "floor_core unit checks: " << (g_checks - g_failures) << "/" << g_checks
              << " passed\n";
    return (g_failures == 0) ? 0 : 1;
}
