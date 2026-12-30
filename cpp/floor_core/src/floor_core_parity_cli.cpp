// SPDX-License-Identifier: LicenseRef-MITNC-1.1
// Copyright (c) 2026 DistantHill
//
// Minimal line-oriented parity runner for golden-trace verification against the
// project's Python reference modules in floor_reasoner/. Zero external dependencies.

#include <cmath>
#include <iomanip>
#include <iostream>
#include <limits>
#include <map>
#include <optional>
#include <sstream>
#include <string>
#include <vector>

#include "floor_core/elevator_vz_fsm.hpp"
#include "floor_core/sprt.hpp"

namespace {

std::string json_escape(std::string_view s) {
    std::string out;
    out.reserve(s.size() + 4);
    for (unsigned char c : s) {
        switch (c) {
            case '"': out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\b': out += "\\b"; break;
            case '\f': out += "\\f"; break;
            case '\n': out += "\\n"; break;
            case '\r': out += "\\r"; break;
            case '\t': out += "\\t"; break;
            default:
                if (c < 0x20) {
                    std::ostringstream oss;
                    oss << "\\u" << std::hex << std::setw(4) << std::setfill('0')
                        << static_cast<int>(c);
                    out += oss.str();
                } else {
                    out.push_back(static_cast<char>(c));
                }
        }
    }
    return out;
}

std::vector<std::string> split_tab(const std::string& line) {
    std::vector<std::string> fields;
    std::size_t start = 0;
    while (true) {
        const std::size_t pos = line.find('\t', start);
        if (pos == std::string::npos) {
            fields.push_back(line.substr(start));
            break;
        }
        fields.push_back(line.substr(start, pos - start));
        start = pos + 1;
    }
    return fields;
}

std::vector<std::string> split_comma(const std::string& s) {
    std::vector<std::string> out;
    if (s.empty() || s == "-") {
        return out;
    }
    std::size_t start = 0;
    while (true) {
        const std::size_t pos = s.find(',', start);
        if (pos == std::string::npos) {
            out.push_back(s.substr(start));
            break;
        }
        out.push_back(s.substr(start, pos - start));
        start = pos + 1;
    }
    return out;
}

std::optional<int> opt_int(const std::string& s) {
    if (s.empty() || s == "-") {
        return std::nullopt;
    }
    return std::stoi(s);
}

std::optional<double> opt_double(const std::string& s) {
    if (s.empty() || s == "-") {
        return std::nullopt;
    }
    return std::stod(s);
}

bool parse_bool(const std::string& s) {
    return (s == "1" || s == "true" || s == "True");
}

std::optional<bool> opt_bool(const std::string& s) {
    if (s.empty() || s == "-") {
        return std::nullopt;
    }
    return parse_bool(s);
}

void print_json_double(std::ostream& os, double v) {
    if (std::isfinite(v)) {
        os << std::setprecision(17) << v;
    } else {
        os << "null";
    }
}

void print_reasoner_status(const floor_core::ReasonerStatus& st, std::string_view tag) {
    std::cout << "{\"tag\":\"" << json_escape(tag) << "\""
              << ",\"state\":\"" << json_escape(st.state) << "\""
              << ",\"epoch\":" << st.epoch
              << ",\"locked_floor\":";
    if (st.locked_floor.has_value()) {
        std::cout << *st.locked_floor;
    } else {
        std::cout << "null";
    }
    std::cout << ",\"best_floor_estimate\":" << st.best_floor_estimate
              << ",\"max_posterior\":";
    print_json_double(std::cout, st.max_posterior);
    std::cout << ",\"inferred_grammar\":\"" << json_escape(st.inferred_grammar) << "\""
              << ",\"num_independent_signs\":" << st.num_independent_signs
              << ",\"num_room_signs\":" << st.num_room_signs
              << ",\"num_explicit_signs\":" << st.num_explicit_signs
              << ",\"conflict_veto\":" << (st.conflict_veto ? "true" : "false")
              << ",\"is_in_stair_transit\":" << (st.is_in_stair_transit ? "true" : "false")
              << ",\"independent_sign_texts\":[";
    for (std::size_t i = 0; i < st.independent_sign_texts.size(); ++i) {
        if (i > 0) {
            std::cout << ',';
        }
        std::cout << '"' << json_escape(st.independent_sign_texts[i]) << '"';
    }
    std::cout << "],\"floor_posterior\":{";
    bool first = true;
    for (const auto& [fl, p] : st.floor_posterior) {
        if (!first) {
            std::cout << ',';
        }
        first = false;
        std::cout << '"' << fl << "\":";
        print_json_double(std::cout, p);
    }
    std::cout << "},\"grammar_posterior\":{";
    first = true;
    for (const auto& [gn, p] : st.grammar_posterior) {
        if (!first) {
            std::cout << ',';
        }
        first = false;
        std::cout << '"' << json_escape(gn) << "\":";
        print_json_double(std::cout, p);
    }
    std::cout << "}}\n";
}

int run_sprt_mode() {
    floor_core::SPRTFloorReasoner reasoner;
    std::string line;
    while (std::getline(std::cin, line)) {
        if (!line.empty() && line.back() == '\r') {
            line.pop_back();
        }
        if (line.empty()) {
            continue;
        }
        const auto f = split_tab(line);
        const std::string& cmd = f[0];
        if (cmd == "INIT" && f.size() >= 10) {
            // INIT min_floor max_floor include_zero lock_thresh min_signs min_disp max_dz f_prev dir prev_texts [ride_dur] [sep_ground]
            floor_core::ReasonerConfig cfg;
            cfg.min_floor = std::stoi(f[1]);
            cfg.max_floor = std::stoi(f[2]);
            cfg.include_zero_floor = parse_bool(f[3]);
            cfg.lock_posterior_thresh = std::stod(f[4]);
            cfg.min_independent_signs = std::stoi(f[5]);
            cfg.min_sign_displacement_m = std::stod(f[6]);
            cfg.max_same_floor_dz_m = std::stod(f[7]);
            const auto f_prev = opt_int(f[8]);
            const std::string dir = (f[9] == "-") ? "" : f[9];
            const auto prev_texts = (f.size() >= 11) ? split_comma(f[10]) : std::vector<std::string>{};
            const auto ride_dur = (f.size() >= 12) ? opt_double(f[11]) : std::nullopt;
            if (f.size() >= 13) {
                cfg.has_separate_ground_floor = parse_bool(f[12]);
            }
            reasoner = floor_core::SPRTFloorReasoner(cfg, f_prev, dir, prev_texts, ride_dur);
            print_reasoner_status(reasoner.get_status(), "INIT");
        } else if (cmd == "UPDATE" && f.size() >= 7) {
            // UPDATE raw_text ox oy oz z_h transit [timestamp]
            std::optional<std::array<double, 2>> xy;
            if (f[2] != "-" && f[3] != "-") {
                xy = std::array<double, 2>{std::stod(f[2]), std::stod(f[3])};
            }
            const auto oz = opt_double(f[4]);
            const auto zh = opt_double(f[5]);
            const bool transit = parse_bool(f[6]);
            const auto ts = (f.size() >= 8) ? opt_double(f[7]) : std::nullopt;
            const auto st = reasoner.update(f[1], xy, oz, zh, ts, transit);
            print_reasoner_status(st, "UPDATE");
        } else if (cmd == "ODOM_Z" && f.size() >= 3) {
            // ODOM_Z z transit
            const auto ev = reasoner.notify_odom_z(std::stod(f[1]), parse_bool(f[2]));
            std::cout << "{\"tag\":\"ODOM_Z\",\"reset\":" << (ev.has_value() ? "true" : "false");
            if (ev.has_value()) {
                std::cout << ",\"dir\":\"" << json_escape(ev->dir) << "\""
                          << ",\"dz_m\":";
                print_json_double(std::cout, ev->dz_m);
                std::cout << ",\"cleared_signs\":[";
                for (std::size_t i = 0; i < ev->cleared_signs.size(); ++i) {
                    if (i > 0) {
                        std::cout << ',';
                    }
                    std::cout << '"' << json_escape(ev->cleared_signs[i]) << '"';
                }
                std::cout << ']';
            }
            std::cout << ",\"state\":\"" << json_escape(reasoner.state()) << "\""
                      << ",\"epoch\":" << reasoner.epoch() << "}\n";
            if (f.size() >= 4 && parse_bool(f[3])) {
                print_reasoner_status(reasoner.get_status(), "STATUS");
            }
        } else if (cmd == "NORM" && f.size() >= 2) {
            std::cout << "{\"tag\":\"NORM\",\"value\":\""
                      << json_escape(floor_core::normalize_sign_text(f[1])) << "\"}\n";
        } else if (cmd == "STATUS") {
            print_reasoner_status(reasoner.get_status(), "STATUS");
        } else {
            std::cerr << "Unknown SPRT command: " << line << "\n";
            return 2;
        }
    }
    return 0;
}

int run_vz_mode() {
    floor_core::VzVarianceElevatorFSM fsm;
    std::string line;
    while (std::getline(std::cin, line)) {
        if (!line.empty() && line.back() == '\r') {
            line.pop_back();
        }
        if (line.empty()) {
            continue;
        }
        const auto f = split_tab(line);
        const std::string& cmd = f[0];
        if (cmd == "INIT" && f.size() >= 5) {
            // INIT enable_lpf tau_lpf_s acc_in_g az_clip_m_s2
            floor_core::ElevatorFsmConfig cfg;
            cfg.enable_lpf = parse_bool(f[1]);
            cfg.tau_lpf_s = std::stod(f[2]);
            cfg.acc_in_g = opt_bool(f[3]);
            cfg.az_clip_m_s2 = std::stod(f[4]);
            fsm = floor_core::VzVarianceElevatorFSM(cfg);
        } else if (cmd == "STEP" && f.size() >= 9) {
            // STEP ts ax ay az gx gy gz in_cabin [qx qy qz qw]
            const double ts = std::stod(f[1]);
            const std::array<double, 3> a = {std::stod(f[2]), std::stod(f[3]), std::stod(f[4])};
            const std::array<double, 3> w = {std::stod(f[5]), std::stod(f[6]), std::stod(f[7])};
            const bool in_cabin = parse_bool(f[8]);
            std::optional<std::array<double, 4>> q;
            if (f.size() >= 13 && f[9] != "-") {
                q = std::array<double, 4>{
                    std::stod(f[9]), std::stod(f[10]), std::stod(f[11]), std::stod(f[12])};
            }
            const auto ev = fsm.update(ts, a, w, in_cabin, q);
            if (ev.has_value()) {
                std::cout << "{\"tag\":\"EVENT\""
                          << ",\"event\":\"" << json_escape(ev->event) << "\""
                          << ",\"phase\":\"" << json_escape(ev->phase) << "\""
                          << ",\"reason\":\"" << json_escape(ev->reason) << "\""
                          << ",\"dir\":\"" << json_escape(ev->dir) << "\""
                          << ",\"stamp_s\":";
                print_json_double(std::cout, ev->stamp_s);
                std::cout << ",\"vz_m_s\":";
                print_json_double(std::cout, ev->vz_m_s);
                std::cout << ",\"vz_var\":";
                print_json_double(std::cout, ev->vz_var);
                std::cout << ",\"ride_duration_s\":";
                print_json_double(std::cout, ev->ride_duration_s);
                std::cout << ",\"raw_dz_m\":";
                print_json_double(std::cout, ev->raw_dz_m);
                std::cout << ",\"zupt_dz_m\":";
                print_json_double(std::cout, ev->zupt_dz_m);
                std::cout << ",\"v_peak_m_s\":";
                print_json_double(std::cout, ev->v_peak_m_s);
                std::cout << ",\"v_end_drift_m_s\":";
                print_json_double(std::cout, ev->v_end_drift_m_s);
                std::cout << ",\"ride_dyaw_rad\":";
                print_json_double(std::cout, ev->ride_dyaw_rad);
                std::cout << ",\"confidence\":";
                print_json_double(std::cout, ev->confidence);
                std::cout << "}\n";
            }
        } else if (cmd == "SUMMARY") {
            std::cout << "{\"tag\":\"SUMMARY\""
                      << ",\"phase\":\"" << json_escape(floor_core::to_string(fsm.phase())) << "\""
                      << ",\"semantic_state\":\""
                      << json_escape(floor_core::to_string(fsm.semantic_state())) << "\""
                      << ",\"rides_completed\":" << fsm.rides_completed()
                      << ",\"az_lpf\":";
            print_json_double(std::cout, fsm.az_lpf());
            std::cout << ",\"vz_est\":";
            print_json_double(std::cout, fsm.vz_est());
            std::cout << ",\"vz_var\":";
            print_json_double(std::cout, fsm.vz_var());
            std::cout << ",\"az_bias_est\":";
            print_json_double(std::cout, fsm.az_bias_est());
            std::cout << "}\n";
        } else {
            std::cerr << "Unknown VZ command: " << line << "\n";
            return 2;
        }
    }
    return 0;
}

}  // namespace

int main(int argc, char** argv) {
    if (argc != 2) {
        std::cerr << "Usage: floor_core_parity_cli <sprt|vz>\n";
        return 1;
    }
    const std::string mode(argv[1]);
    if (mode == "sprt") {
        return run_sprt_mode();
    }
    if (mode == "vz") {
        return run_vz_mode();
    }
    std::cerr << "Invalid mode: " << mode << "\n";
    return 1;
}
