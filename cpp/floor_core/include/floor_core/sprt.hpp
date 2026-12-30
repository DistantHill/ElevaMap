// SPDX-License-Identifier: LicenseRef-MITNC-1.1
// Copyright (c) 2026 DistantHill
//
// Clean-room, zero-dependency, header-only C++20 sequential Bayesian / SPRT
// multi-grammar floor inference core. Implemented strictly from first-principles
// math and the project's own Python specification in floor_reasoner/sprt_floor_reasoner.py.
//
// Status notice: Python floor_reasoner/ remains the live supervisor; cpp/floor_core/
// is a clean-room reference and accelerator library.

#pragma once

#include <algorithm>
#include <array>
#include <cctype>
#include <cmath>
#include <cstddef>
#include <limits>
#include <map>
#include <memory>
#include <numeric>
#include <optional>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

namespace floor_core {

// ---------------------------------------------------------------------------
// 1. Generic Log-Odds Sequential Probability Ratio Test (SPRT) primitives
// ---------------------------------------------------------------------------

enum class SprtDecision {
    PENDING,
    LOCKED,
    LOCKED_H1,
    LOCKED_H0,
};

inline std::string_view to_string(SprtDecision d) noexcept {
    switch (d) {
        case SprtDecision::PENDING: return "PENDING";
        case SprtDecision::LOCKED: return "LOCKED";
        case SprtDecision::LOCKED_H1: return "LOCKED_H1";
        case SprtDecision::LOCKED_H0: return "LOCKED_H0";
    }
    return "PENDING";
}

// Numerically stable log-sum-exp for a non-empty vector of log weights.
inline double log_sum_exp(const std::vector<double>& log_vals) noexcept {
    if (log_vals.empty()) {
        return -std::numeric_limits<double>::infinity();
    }
    double m = log_vals[0];
    for (double v : log_vals) {
        if (v > m) {
            m = v;
        }
    }
    if (!std::isfinite(m)) {
        return m;
    }
    double s = 0.0;
    for (double v : log_vals) {
        s += std::exp(v - m);
    }
    return m + std::log(s);
}

// Normalize a vector of log weights into a probability simplex vector summing to 1.
inline std::vector<double> normalize_log_weights(const std::vector<double>& log_vals) {
    const std::size_t n = log_vals.size();
    if (n == 0) {
        return {};
    }
    const double lse = log_sum_exp(log_vals);
    if (!std::isfinite(lse)) {
        return std::vector<double>(n, 1.0 / static_cast<double>(n));
    }
    std::vector<double> probs(n, 0.0);
    double sum = 0.0;
    for (std::size_t i = 0; i < n; ++i) {
        probs[i] = std::exp(log_vals[i] - lse);
        sum += probs[i];
    }
    if (sum > 0.0 && std::isfinite(sum)) {
        for (double& p : probs) {
            p /= sum;
        }
        return probs;
    }
    return std::vector<double>(n, 1.0 / static_cast<double>(n));
}

// Binary Wald SPRT accumulator with clamped likelihood ratios and safe sigmoid.
class BinaryLogOddsSprt {
public:
    struct Config {
        double alpha = 0.05;          // Type-I false-lock target
        double beta = 0.05;           // Type-II miss target
        double lr_min = 1e-6;         // Lower likelihood-ratio clamp (> 0)
        double lr_max = 1e6;          // Upper likelihood-ratio clamp (> lr_min)
        double prior_prob = 0.5;      // Initial P(H1) in (0, 1)
        std::size_t min_observations = 1;
    };

    explicit BinaryLogOddsSprt(Config cfg)
        : cfg_(cfg),
          log_lr_min_(std::log(std::max(1e-300, cfg.lr_min))),
          log_lr_max_(std::log(std::max(cfg.lr_min, cfg.lr_max))),
          upper_thresh_(std::log((1.0 - cfg.beta) / cfg.alpha)),
          lower_thresh_(std::log(cfg.beta / (1.0 - cfg.alpha))) {
        reset(cfg_.prior_prob);
    }

    BinaryLogOddsSprt() : BinaryLogOddsSprt(Config{}) {}

    void reset(double prior_prob = -1.0) noexcept {
        const double p = (prior_prob > 0.0 && prior_prob < 1.0 && std::isfinite(prior_prob))
                             ? prior_prob
                             : std::clamp(cfg_.prior_prob, 1e-12, 1.0 - 1e-12);
        log_odds_ = std::log(p / (1.0 - p));
        observations_ = 0;
        decision_ = SprtDecision::PENDING;
    }

    // Update log-odds using likelihood ratio P(x|H1) / P(x|H0), clamped to [lr_min, lr_max].
    SprtDecision update_lr(double likelihood_ratio) noexcept {
        if (!std::isfinite(likelihood_ratio) || likelihood_ratio <= 0.0) {
            return decision_;
        }
        const double log_lr = std::clamp(std::log(likelihood_ratio), log_lr_min_, log_lr_max_);
        return update_log_lr(log_lr);
    }

    // Update log-odds directly in log space, clamped to [log(lr_min), log(lr_max)].
    SprtDecision update_log_lr(double log_lr) noexcept {
        if (!std::isfinite(log_lr)) {
            return decision_;
        }
        log_odds_ += std::clamp(log_lr, log_lr_min_, log_lr_max_);
        ++observations_;
        if (decision_ == SprtDecision::PENDING && observations_ >= cfg_.min_observations) {
            if (log_odds_ >= upper_thresh_) {
                decision_ = SprtDecision::LOCKED_H1;
            } else if (log_odds_ <= lower_thresh_) {
                decision_ = SprtDecision::LOCKED_H0;
            }
        }
        return decision_;
    }

    double log_odds() const noexcept { return log_odds_; }
    double upper_threshold() const noexcept { return upper_thresh_; }
    double lower_threshold() const noexcept { return lower_thresh_; }
    std::size_t observations() const noexcept { return observations_; }
    SprtDecision decision() const noexcept { return decision_; }

    double posterior_h1() const noexcept {
        if (log_odds_ >= 0.0) {
            const double e = std::exp(-log_odds_);
            return 1.0 / (1.0 + e);
        }
        const double e = std::exp(log_odds_);
        return e / (1.0 + e);
    }

private:
    Config cfg_;
    double log_lr_min_;
    double log_lr_max_;
    double upper_thresh_;
    double lower_thresh_;
    double log_odds_ = 0.0;
    std::size_t observations_ = 0;
    SprtDecision decision_ = SprtDecision::PENDING;
};

// Multi-hypothesis log-odds SPRT with clamped relative likelihood ratios.
class LogOddsSprt {
public:
    struct Config {
        double lock_posterior_thresh = 0.90;
        std::size_t min_observations = 2;
        double lr_min = 1e-6;
        double lr_max = 1e6;
    };

    explicit LogOddsSprt(std::vector<double> prior_probs, Config cfg)
        : cfg_(cfg),
          log_lr_min_(std::log(std::max(1e-300, cfg.lr_min))),
          log_lr_max_(std::log(std::max(cfg.lr_min, cfg.lr_max))) {
        reset(prior_probs);
    }

    explicit LogOddsSprt(std::size_t num_hypotheses, Config cfg)
        : LogOddsSprt(std::vector<double>(num_hypotheses, 1.0), cfg) {}

    explicit LogOddsSprt(std::size_t num_hypotheses)
        : LogOddsSprt(num_hypotheses, Config{}) {}

    void reset(const std::vector<double>& prior_probs) {
        const std::size_t n = prior_probs.size();
        log_post_.assign(n, 0.0);
        if (n > 0) {
            double sum = 0.0;
            for (double p : prior_probs) {
                sum += (std::isfinite(p) && p > 0.0) ? p : 0.0;
            }
            if (sum > 0.0) {
                for (std::size_t i = 0; i < n; ++i) {
                    const double p = (std::isfinite(prior_probs[i]) && prior_probs[i] > 0.0)
                                         ? (prior_probs[i] / sum)
                                         : 1e-300;
                    log_post_[i] = std::log(std::max(1e-300, p));
                }
            } else {
                const double u = -std::log(static_cast<double>(n));
                std::fill(log_post_.begin(), log_post_.end(), u);
            }
            const double lse = log_sum_exp(log_post_);
            for (double& v : log_post_) {
                v -= lse;
            }
        }
        observations_ = 0;
        decision_ = SprtDecision::PENDING;
        locked_index_.reset();
    }

    // Update hypothesis log-posteriors using positive likelihoods P(x | H_i).
    // Relative likelihood ratios against the mean positive likelihood are clamped
    // to [lr_min, lr_max] before log-sum-exp normalization.
    SprtDecision update(const std::vector<double>& likelihoods, bool conflict_veto = false) {
        const std::size_t n = log_post_.size();
        if (n == 0 || likelihoods.size() != n) {
            return decision_;
        }
        double mean_l = 0.0;
        std::size_t valid_count = 0;
        for (double l : likelihoods) {
            if (std::isfinite(l) && l > 0.0) {
                mean_l += l;
                ++valid_count;
            }
        }
        if (valid_count == 0) {
            return decision_;
        }
        mean_l /= static_cast<double>(valid_count);
        for (std::size_t i = 0; i < n; ++i) {
            const double l = (std::isfinite(likelihoods[i]) && likelihoods[i] > 0.0)
                                 ? likelihoods[i]
                                 : (mean_l * cfg_.lr_min);
            const double clamped_log_lr =
                std::clamp(std::log(l / mean_l), log_lr_min_, log_lr_max_);
            log_post_[i] += clamped_log_lr;
        }
        const double lse = log_sum_exp(log_post_);
        for (double& v : log_post_) {
            v -= lse;
        }
        ++observations_;

        if (decision_ == SprtDecision::PENDING && !conflict_veto &&
            observations_ >= cfg_.min_observations) {
            const auto [best_idx, best_p] = best_hypothesis();
            if (best_p >= cfg_.lock_posterior_thresh) {
                decision_ = SprtDecision::LOCKED;
                locked_index_ = best_idx;
            }
        }
        return decision_;
    }

    std::vector<double> posteriors() const { return normalize_log_weights(log_post_); }
    const std::vector<double>& log_posteriors() const noexcept { return log_post_; }
    SprtDecision decision() const noexcept { return decision_; }
    std::optional<std::size_t> locked_index() const noexcept { return locked_index_; }
    std::size_t observations() const noexcept { return observations_; }

    std::pair<std::size_t, double> best_hypothesis() const {
        const std::vector<double> p = posteriors();
        if (p.empty()) {
            return {0, 0.0};
        }
        std::size_t best = 0;
        for (std::size_t i = 1; i < p.size(); ++i) {
            if (p[i] > p[best]) {
                best = i;
            }
        }
        return {best, p[best]};
    }

private:
    Config cfg_;
    double log_lr_min_;
    double log_lr_max_;
    std::vector<double> log_post_;
    std::size_t observations_ = 0;
    SprtDecision decision_ = SprtDecision::PENDING;
    std::optional<std::size_t> locked_index_;
};

// ---------------------------------------------------------------------------
// 2. Sign normalization & empirical OCR character-confusion likelihood model
// ---------------------------------------------------------------------------

namespace detail {

inline bool is_ascii_digit(char c) noexcept {
    return c >= '0' && c <= '9';
}

inline bool is_ascii_upper_alnum(char c) noexcept {
    return (c >= '0' && c <= '9') || (c >= 'A' && c <= 'Z');
}

inline bool all_ascii_digits(std::string_view s) noexcept {
    if (s.empty()) {
        return false;
    }
    for (char c : s) {
        if (!is_ascii_digit(c)) {
            return false;
        }
    }
    return true;
}

inline std::string trim_ascii(std::string_view sv) {
    std::size_t b = 0;
    std::size_t e = sv.size();
    while (b < e && std::isspace(static_cast<unsigned char>(sv[b])) != 0) {
        ++b;
    }
    while (e > b && std::isspace(static_cast<unsigned char>(sv[e - 1])) != 0) {
        --e;
    }
    return std::string(sv.substr(b, e - b));
}

inline std::string to_upper_ascii(std::string s) {
    for (char& c : s) {
        if (c >= 'a' && c <= 'z') {
            c = static_cast<char>(c - ('a' - 'A'));
        }
    }
    return s;
}

inline const std::unordered_map<std::string, int>& chinese_floor_map() {
    static const std::unordered_map<std::string, int> kMap = {
        {"\xE5\x9C\xB0\xE4\xB8\x8B\xE4\xB8\x89\xE5\xB1\x82", -3},  // 地下三层
        {"\xE8\xB4\x9F\xE4\xB8\x89\xE5\xB1\x82", -3},              // 负三层
        {"\xE5\x9C\xB0\xE4\xB8\x8B\xE4\xBA\x8C\xE5\xB1\x82", -2},  // 地下二层
        {"\xE8\xB4\x9F\xE4\xBA\x8C\xE5\xB1\x82", -2},              // 负二层
        {"\xE5\x9C\xB0\xE4\xB8\x8B\xE4\xB8\x80\xE5\xB1\x82", -1},  // 地下一层
        {"\xE8\xB4\x9F\xE4\xB8\x80\xE5\xB1\x82", -1},              // 负一层
        {"\xE9\xA6\x96\xE5\xB1\x82", 1},                           // 首层
        {"\xE4\xB8\x80\xE5\xB1\x82", 1},                           // 一层
        {"\xE4\xBA\x8C\xE5\xB1\x82", 2},                           // 二层
        {"\xE4\xB8\x89\xE5\xB1\x82", 3},                           // 三层
        {"\xE5\x9B\x9B\xE5\xB1\x82", 4},                           // 四层
        {"\xE4\xBA\x94\xE5\xB1\x82", 5},                           // 五层
        {"\xE5\x85\xAD\xE5\xB1\x82", 6},                           // 六层
        {"\xE4\xB8\x83\xE5\xB1\x82", 7},                           // 七层
        {"\xE5\x85\xAB\xE5\xB1\x82", 8},                           // 八层
        {"\xE4\xB9\x9D\xE5\xB1\x82", 9},                           // 九层
        {"\xE5\x8D\x81\xE5\xB1\x82", 10},                          // 十层
        {"\xE5\x8D\x81\xE4\xB8\x80\xE5\xB1\x82", 11},              // 十一层
        {"\xE5\x8D\x81\xE4\xBA\x8C\xE5\xB1\x82", 12},              // 十二层
    };
    return kMap;
}

struct ConfusionEntry {
    char obs;
    double prob;
};

struct ConfusionRow {
    char true_ch;
    std::array<ConfusionEntry, 5> entries;
    std::size_t count;
    double off_diag_sum;
};

inline const ConfusionRow* find_confusion_row(char true_ch) noexcept {
    static constexpr std::array<ConfusionRow, 18> kRows = {{
        {'0', {{{'O', 0.025}, {'D', 0.010}, {'Q', 0.008}, {'8', 0.008}, {'6', 0.007}}}, 5, 0.058},
        {'1', {{{'I', 0.022}, {'L', 0.015}, {'7', 0.015}, {'4', 0.004}, {'\0', 0.0}}}, 4, 0.056},
        {'2', {{{'Z', 0.020}, {'7', 0.012}, {'3', 0.012}, {'8', 0.005}, {'\0', 0.0}}}, 4, 0.049},
        {'3', {{{'8', 0.022}, {'2', 0.012}, {'9', 0.010}, {'5', 0.008}, {'\0', 0.0}}}, 4, 0.052},
        {'4', {{{'A', 0.018}, {'9', 0.010}, {'1', 0.010}, {'\0', 0.0}, {'\0', 0.0}}}, 3, 0.038},
        {'5', {{{'S', 0.022}, {'6', 0.015}, {'3', 0.010}, {'8', 0.006}, {'\0', 0.0}}}, 4, 0.053},
        {'6', {{{'8', 0.018}, {'G', 0.015}, {'5', 0.012}, {'0', 0.010}, {'\0', 0.0}}}, 4, 0.055},
        {'7', {{{'1', 0.020}, {'2', 0.012}, {'T', 0.008}, {'\0', 0.0}, {'\0', 0.0}}}, 3, 0.040},
        {'8', {{{'B', 0.022}, {'3', 0.020}, {'6', 0.012}, {'0', 0.008}, {'9', 0.008}}}, 5, 0.070},
        {'9', {{{'8', 0.015}, {'4', 0.010}, {'3', 0.010}, {'G', 0.005}, {'\0', 0.0}}}, 4, 0.040},
        {'A', {{{'4', 0.025}, {'8', 0.008}, {'H', 0.008}, {'\0', 0.0}, {'\0', 0.0}}}, 3, 0.041},
        {'B', {{{'8', 0.035}, {'6', 0.010}, {'D', 0.008}, {'R', 0.006}, {'\0', 0.0}}}, 4, 0.059},
        {'C', {{{'G', 0.015}, {'0', 0.010}, {'O', 0.010}, {'\0', 0.0}, {'\0', 0.0}}}, 3, 0.035},
        {'D', {{{'0', 0.025}, {'O', 0.020}, {'B', 0.010}, {'\0', 0.0}, {'\0', 0.0}}}, 3, 0.055},
        {'E', {{{'F', 0.025}, {'B', 0.010}, {'8', 0.006}, {'\0', 0.0}, {'\0', 0.0}}}, 3, 0.041},
        {'F', {{{'E', 0.025}, {'P', 0.012}, {'T', 0.006}, {'\0', 0.0}, {'\0', 0.0}}}, 3, 0.043},
        {'G', {{{'6', 0.030}, {'C', 0.015}, {'0', 0.010}, {'\0', 0.0}, {'\0', 0.0}}}, 3, 0.055},
        {'L', {{{'1', 0.028}, {'I', 0.018}, {'\0', 0.0}, {'\0', 0.0}, {'\0', 0.0}}}, 2, 0.046},
    }};
    for (const auto& row : kRows) {
        if (row.true_ch == true_ch) {
            return &row;
        }
    }
    return nullptr;
}

inline std::string format_two_digits(int val) {
    std::string out(2, '0');
    out[0] = static_cast<char>('0' + ((val / 10) % 10));
    out[1] = static_cast<char>('0' + (val % 10));
    return out;
}

}  // namespace detail

// Normalize raw OCR doorplate/floor text while preserving floor semantics.
inline std::string normalize_sign_text(std::string_view raw_text) {
    if (raw_text.empty()) {
        return {};
    }
    std::string s = detail::to_upper_ascii(detail::trim_ascii(raw_text));
    if (s.empty()) {
        return {};
    }
    const auto& cn_map = detail::chinese_floor_map();
    if (auto it = cn_map.find(s); it != cn_map.end()) {
        const int fl = it->second;
        return (fl < 0) ? ("B" + std::to_string(-fl)) : (std::to_string(fl) + "F");
    }
    // Check regex (-?\d+)\s*层 (UTF-8: "\xE5\xB1\x82")
    constexpr std::string_view kLayerUtf8 = "\xE5\xB1\x82";
    if (s.size() > kLayerUtf8.size() &&
        s.compare(s.size() - kLayerUtf8.size(), kLayerUtf8.size(), kLayerUtf8) == 0) {
        std::size_t end_ws = s.size() - kLayerUtf8.size();
        while (end_ws > 0 && std::isspace(static_cast<unsigned char>(s[end_ws - 1])) != 0) {
            --end_ws;
        }
        std::string_view num_part(s.data(), end_ws);
        std::size_t start_idx = 0;
        bool neg = false;
        if (!num_part.empty() && num_part[0] == '-') {
            neg = true;
            start_idx = 1;
        }
        if (start_idx < num_part.size() &&
            detail::all_ascii_digits(num_part.substr(start_idx))) {
            int val = 0;
            bool overflow = false;
            for (std::size_t i = start_idx; i < num_part.size(); ++i) {
                const int d = num_part[i] - '0';
                if (val > 1000000) {
                    overflow = true;
                    break;
                }
                val = val * 10 + d;
            }
            if (!overflow) {
                if (neg) {
                    val = -val;
                }
                if (val < 0) {
                    return "B" + std::to_string(-val);
                }
                if (val > 0) {
                    return std::to_string(val) + "F";
                }
            }
        }
    }
    // Strip ASCII whitespace, '_', '.', '·' (C2 B7), and '•' (E2 80 A2).
    std::string cleaned;
    cleaned.reserve(s.size());
    for (std::size_t i = 0; i < s.size();) {
        const unsigned char ch = static_cast<unsigned char>(s[i]);
        if (std::isspace(ch) != 0 || ch == '_' || ch == '.') {
            ++i;
            continue;
        }
        if (ch == 0xC2 && i + 1 < s.size() && static_cast<unsigned char>(s[i + 1]) == 0xB7) {
            i += 2;
            continue;
        }
        if (ch == 0xE2 && i + 2 < s.size() && static_cast<unsigned char>(s[i + 1]) == 0x80 &&
            static_cast<unsigned char>(s[i + 2]) == 0xA2) {
            i += 3;
            continue;
        }
        cleaned.push_back(s[i]);
        ++i;
    }
    // Strip hyphen in [A-Z0-9]-[0-9]{3,4}
    if ((cleaned.size() == 5 || cleaned.size() == 6) &&
        detail::is_ascii_upper_alnum(cleaned[0]) && cleaned[1] == '-' &&
        detail::all_ascii_digits(std::string_view(cleaned).substr(2))) {
        cleaned.erase(1, 1);
    }
    return cleaned;
}

// Empirical single-character OCR observation probability P(obs_ch | true_ch).
inline double char_confusion_prob(char obs_ch, char true_ch, double residual = 0.0004) noexcept {
    const detail::ConfusionRow* row = detail::find_confusion_row(true_ch);
    if (obs_ch == true_ch) {
        const double off_diag = (row != nullptr) ? row->off_diag_sum : 0.03;
        return std::max(0.85, 1.0 - off_diag - 0.01);
    }
    if (row != nullptr) {
        for (std::size_t i = 0; i < row->count; ++i) {
            if (row->entries[i].obs == obs_ch) {
                return row->entries[i].prob;
            }
        }
    }
    return residual;
}

// P_OCR(obs | target) allowing substitutions and 1-char insertion or deletion.
inline double string_confusion_prob(
    std::string_view obs, std::string_view target, double indel_prob = 0.003) noexcept {
    if (obs.empty() || target.empty()) {
        return 0.0;
    }
    const std::size_t len_o = obs.size();
    const std::size_t len_t = target.size();
    if (len_o == len_t) {
        double p = 1.0;
        for (std::size_t i = 0; i < len_o; ++i) {
            p *= char_confusion_prob(obs[i], target[i]);
        }
        return p;
    }
    if (len_o + 1 == len_t) {
        double best = 0.0;
        for (std::size_t skip = 0; skip < len_t; ++skip) {
            double p = indel_prob;
            for (std::size_t i = 0; i < len_o; ++i) {
                const char ct = (i < skip) ? target[i] : target[i + 1];
                p *= char_confusion_prob(obs[i], ct);
            }
            if (p > best) {
                best = p;
            }
        }
        return best;
    }
    if (len_o == len_t + 1) {
        double best = 0.0;
        for (std::size_t skip = 0; skip < len_o; ++skip) {
            double p = indel_prob;
            for (std::size_t i = 0; i < len_t; ++i) {
                const char co = (i < skip) ? obs[i] : obs[i + 1];
                p *= char_confusion_prob(co, target[i]);
            }
            if (p > best) {
                best = p;
            }
        }
        return best;
    }
    return 0.0;
}

// Memoized average confusion likelihood over valid 2-digit room suffixes 01..max_room.
class RoomSuffixCache {
public:
    explicit RoomSuffixCache(int max_room = 40) : max_room_(max_room) {
        suffixes_.reserve(static_cast<std::size_t>(std::max(0, max_room)));
        for (int r = 1; r <= max_room_; ++r) {
            suffixes_.push_back(detail::format_two_digits(r));
        }
    }

    int max_room() const noexcept { return max_room_; }

    double mean_prob(std::string_view obs_suffix) const {
        if (suffixes_.empty()) {
            return 0.0;
        }
        const std::string key(obs_suffix);
        if (auto it = cache_.find(key); it != cache_.end()) {
            return it->second;
        }
        double total = 0.0;
        if (obs_suffix.size() != 2) {
            for (const std::string& s : suffixes_) {
                total += string_confusion_prob(obs_suffix, s);
            }
        } else {
            const char c0 = obs_suffix[0];
            const char c1 = obs_suffix[1];
            for (const std::string& s : suffixes_) {
                total += char_confusion_prob(c0, s[0]) * char_confusion_prob(c1, s[1]);
            }
        }
        const double val = total / static_cast<double>(suffixes_.size());
        if (cache_.size() < 4096) {
            cache_.emplace(key, val);
        }
        return val;
    }

private:
    int max_room_;
    std::vector<std::string> suffixes_;
    mutable std::unordered_map<std::string, double> cache_;
};

// ---------------------------------------------------------------------------
// 3. Pluggable architectural sign naming grammars
// ---------------------------------------------------------------------------

class GrammarPlugin {
public:
    virtual ~GrammarPlugin() = default;
    virtual std::string_view name() const noexcept = 0;
    virtual std::string_view family() const noexcept = 0;
    virtual double prior_weight() const noexcept = 0;
    virtual bool is_room_grammar() const noexcept = 0;
    virtual double confusion_likelihood(
        std::string_view norm_obs, int floor, const RoomSuffixCache& suffix_cache) const = 0;
    virtual std::optional<int> exact_parse_floor(std::string_view norm_obs) const = 0;
};

class FRRGrammar final : public GrammarPlugin {
public:
    explicit FRRGrammar(
        int min_floor = 1, int max_floor = 9, int max_room = 40, double prior_weight = 0.42)
        : min_floor_(min_floor),
          max_floor_(max_floor),
          max_room_(max_room),
          prior_weight_(prior_weight) {}

    std::string_view name() const noexcept override { return "F_RR"; }
    std::string_view family() const noexcept override { return "F_RR"; }
    double prior_weight() const noexcept override { return prior_weight_; }
    bool is_room_grammar() const noexcept override { return true; }

    std::optional<int> exact_parse_floor(std::string_view norm_obs) const override {
        if (norm_obs.size() == 3 && detail::all_ascii_digits(norm_obs)) {
            const int f = norm_obs[0] - '0';
            const int r = (norm_obs[1] - '0') * 10 + (norm_obs[2] - '0');
            if (min_floor_ <= f && f <= max_floor_ && 1 <= r && r <= max_room_) {
                return f;
            }
        }
        return std::nullopt;
    }

    double confusion_likelihood(
        std::string_view norm_obs, int floor, const RoomSuffixCache& suffix_cache) const override {
        if (floor < min_floor_ || floor > max_floor_) {
            return 0.0;
        }
        const std::string f_str = std::to_string(floor);
        if (f_str.size() != 1) {
            return 0.0;
        }
        const char f_ch = f_str[0];
        const std::size_t n = norm_obs.size();
        if (n == 3) {
            return char_confusion_prob(norm_obs[0], f_ch) *
                   suffix_cache.mean_prob(norm_obs.substr(1));
        }
        if (n == 2 || n == 4) {
            const double p_f = char_confusion_prob(norm_obs[0], f_ch);
            const double p_r = suffix_cache.mean_prob(norm_obs.substr(1));
            double alt = 0.0;
            if (n == 4) {
                alt = 0.003 * char_confusion_prob(norm_obs[1], f_ch) *
                      suffix_cache.mean_prob(norm_obs.substr(2));
            }
            return std::max(p_f * p_r, alt);
        }
        return 0.0;
    }

private:
    int min_floor_;
    int max_floor_;
    int max_room_;
    double prior_weight_;
};

class FFRRGrammar final : public GrammarPlugin {
public:
    explicit FFRRGrammar(
        int min_floor = 10, int max_floor = 35, int max_room = 40, double prior_weight = 0.23)
        : min_floor_(min_floor),
          max_floor_(max_floor),
          max_room_(max_room),
          prior_weight_(prior_weight) {}

    std::string_view name() const noexcept override { return "FF_RR"; }
    std::string_view family() const noexcept override { return "FF_RR"; }
    double prior_weight() const noexcept override { return prior_weight_; }
    bool is_room_grammar() const noexcept override { return true; }

    std::optional<int> exact_parse_floor(std::string_view norm_obs) const override {
        if (norm_obs.size() == 4 && detail::all_ascii_digits(norm_obs)) {
            const int f = (norm_obs[0] - '0') * 10 + (norm_obs[1] - '0');
            const int r = (norm_obs[2] - '0') * 10 + (norm_obs[3] - '0');
            if (min_floor_ <= f && f <= max_floor_ && 1 <= r && r <= max_room_) {
                return f;
            }
        }
        return std::nullopt;
    }

    double confusion_likelihood(
        std::string_view norm_obs, int floor, const RoomSuffixCache& suffix_cache) const override {
        if (floor < min_floor_ || floor > max_floor_) {
            return 0.0;
        }
        const std::string ff = detail::format_two_digits(floor);
        const std::size_t n = norm_obs.size();
        if (n == 4) {
            const double p_ff = char_confusion_prob(norm_obs[0], ff[0]) *
                                char_confusion_prob(norm_obs[1], ff[1]);
            return p_ff * suffix_cache.mean_prob(norm_obs.substr(2));
        }
        if (n == 3 || n == 5) {
            const double p1 = string_confusion_prob(norm_obs.substr(0, 2), ff) *
                              suffix_cache.mean_prob(norm_obs.substr(2));
            const double p2 = string_confusion_prob(norm_obs.substr(0, n - 2), ff) *
                              suffix_cache.mean_prob(norm_obs.substr(n - 2));
            return std::max(p1, p2);
        }
        return 0.0;
    }

private:
    int min_floor_;
    int max_floor_;
    int max_room_;
    double prior_weight_;
};

class PFRRGrammar final : public GrammarPlugin {
public:
    explicit PFRRGrammar(
        std::string_view prefix,
        int min_floor = 1,
        int max_floor = 9,
        int max_room = 40,
        double prior_weight = 0.03)
        : prefix_(detail::to_upper_ascii(std::string(prefix))),
          name_("P_F_RR(" + prefix_ + ")"),
          min_floor_(min_floor),
          max_floor_(max_floor),
          max_room_(max_room),
          prior_weight_(prior_weight) {}

    std::string_view name() const noexcept override { return name_; }
    std::string_view family() const noexcept override { return "P_F_RR"; }
    double prior_weight() const noexcept override { return prior_weight_; }
    bool is_room_grammar() const noexcept override { return true; }
    std::string_view prefix() const noexcept { return prefix_; }

    std::optional<int> exact_parse_floor(std::string_view norm_obs) const override {
        if (norm_obs.size() == 4 && prefix_.size() == 1 && norm_obs[0] == prefix_[0] &&
            detail::all_ascii_digits(norm_obs.substr(1))) {
            const int f = norm_obs[1] - '0';
            const int r = (norm_obs[2] - '0') * 10 + (norm_obs[3] - '0');
            if (min_floor_ <= f && f <= max_floor_ && 1 <= r && r <= max_room_) {
                return f;
            }
        }
        return std::nullopt;
    }

    double confusion_likelihood(
        std::string_view norm_obs, int floor, const RoomSuffixCache& suffix_cache) const override {
        if (floor < min_floor_ || floor > max_floor_ || prefix_.size() != 1) {
            return 0.0;
        }
        const std::string pf = prefix_ + std::to_string(floor);
        const std::size_t n = norm_obs.size();
        if (n == 4) {
            const double p_pf = char_confusion_prob(norm_obs[0], pf[0]) *
                                char_confusion_prob(norm_obs[1], pf[1]);
            return p_pf * suffix_cache.mean_prob(norm_obs.substr(2));
        }
        if (n == 3 || n == 5) {
            const double p1 = string_confusion_prob(norm_obs.substr(0, 2), pf) *
                              suffix_cache.mean_prob(norm_obs.substr(2));
            const double p2 = string_confusion_prob(norm_obs.substr(0, n - 2), pf) *
                              suffix_cache.mean_prob(norm_obs.substr(n - 2));
            return std::max(p1, p2);
        }
        return 0.0;
    }

private:
    std::string prefix_;
    std::string name_;
    int min_floor_;
    int max_floor_;
    int max_room_;
    double prior_weight_;
};

class ExplicitFloorGrammar final : public GrammarPlugin {
public:
    explicit ExplicitFloorGrammar(
        bool has_separate_ground_floor = false, double prior_weight = 0.15)
        : has_separate_ground_floor_(has_separate_ground_floor), prior_weight_(prior_weight) {}

    std::string_view name() const noexcept override { return "EXPLICIT"; }
    std::string_view family() const noexcept override { return "EXPLICIT"; }
    double prior_weight() const noexcept override { return prior_weight_; }
    bool is_room_grammar() const noexcept override { return false; }

    std::vector<std::string> tokens_for_floor(int floor) const {
        if (floor < 0) {
            const std::string b = std::to_string(-floor);
            return {"B" + b, "LG" + b, "-" + b + "F"};
        }
        if (floor == 0) {
            return {"G", "GF", "0F"};
        }
        if (has_separate_ground_floor_) {
            if (floor == 1) {
                return {"G", "GF", "G1"};
            }
            const std::string lvl = std::to_string(floor - 1);
            return {"L" + lvl, lvl + "F", "F" + lvl};
        }
        if (floor == 1) {
            return {"1F", "F1", "L1", "G", "GF", "G1"};
        }
        const std::string f = std::to_string(floor);
        return {f + "F", "F" + f, "L" + f};
    }

    std::optional<int> exact_parse_floor(std::string_view norm_obs) const override {
        if (norm_obs.empty()) {
            return std::nullopt;
        }
        if (norm_obs == "G" || norm_obs == "GF" || norm_obs == "G1") {
            return 1;
        }
        // (?:B|LG)([1-5])
        if (norm_obs.size() == 2 && norm_obs[0] == 'B' && norm_obs[1] >= '1' &&
            norm_obs[1] <= '5') {
            return -(norm_obs[1] - '0');
        }
        if (norm_obs.size() == 3 && norm_obs[0] == 'L' && norm_obs[1] == 'G' &&
            norm_obs[2] >= '1' && norm_obs[2] <= '5') {
            return -(norm_obs[2] - '0');
        }
        // -([1-5])F
        if (norm_obs.size() == 3 && norm_obs[0] == '-' && norm_obs[1] >= '1' &&
            norm_obs[1] <= '5' && norm_obs[2] == 'F') {
            return -(norm_obs[1] - '0');
        }
        // ([1-9]\d?)F
        if ((norm_obs.size() == 2 || norm_obs.size() == 3) && norm_obs.back() == 'F' &&
            norm_obs[0] >= '1' && norm_obs[0] <= '9' &&
            (norm_obs.size() == 2 || detail::is_ascii_digit(norm_obs[1]))) {
            const int val = (norm_obs.size() == 2)
                                ? (norm_obs[0] - '0')
                                : ((norm_obs[0] - '0') * 10 + (norm_obs[1] - '0'));
            return has_separate_ground_floor_ ? (val + 1) : val;
        }
        // F([1-9]\d?) or L([1-9]\d?)
        if ((norm_obs.size() == 2 || norm_obs.size() == 3) &&
            (norm_obs[0] == 'F' || norm_obs[0] == 'L') && norm_obs[1] >= '1' &&
            norm_obs[1] <= '9' &&
            (norm_obs.size() == 2 || detail::is_ascii_digit(norm_obs[2]))) {
            const int val = (norm_obs.size() == 2)
                                ? (norm_obs[1] - '0')
                                : ((norm_obs[1] - '0') * 10 + (norm_obs[2] - '0'));
            return has_separate_ground_floor_ ? (val + 1) : val;
        }
        return std::nullopt;
    }

    double confusion_likelihood(
        std::string_view norm_obs, int floor, const RoomSuffixCache& /*suffix_cache*/) const override {
        if (norm_obs.size() > 4) {
            return 0.0;
        }
        const auto tokens = tokens_for_floor(floor);
        if (tokens.empty()) {
            return 0.0;
        }
        double best = 0.0;
        for (const auto& tok : tokens) {
            const double p = string_confusion_prob(norm_obs, tok, 0.001);
            if (p > best) {
                best = p;
            }
        }
        return best;
    }

private:
    bool has_separate_ground_floor_;
    double prior_weight_;
};

inline std::pair<std::vector<std::shared_ptr<GrammarPlugin>>, ExplicitFloorGrammar>
build_default_grammars(
    int max_room = 40,
    int ff_max_floor = 35,
    const std::vector<std::string>& prefixes =
        {"8", "6", "1", "2", "3", "5", "7", "9", "A", "B", "C", "D"},
    bool has_separate_ground_floor = false) {
    static const std::unordered_map<std::string, double> kPrefixWeights = {
        {"8", 0.065}, {"6", 0.045}, {"A", 0.035}, {"B", 0.030},
        {"1", 0.030}, {"2", 0.030}, {"3", 0.030},
    };
    constexpr double kDefaultPrefixWeight = 0.017;

    std::vector<std::shared_ptr<GrammarPlugin>> room_grammars;
    room_grammars.push_back(std::make_shared<FRRGrammar>(1, 9, max_room, 0.42));
    room_grammars.push_back(std::make_shared<FFRRGrammar>(10, ff_max_floor, max_room, 0.23));
    for (const auto& p : prefixes) {
        const std::string p_up = detail::to_upper_ascii(p);
        double w = kDefaultPrefixWeight;
        if (auto it = kPrefixWeights.find(p_up); it != kPrefixWeights.end()) {
            w = it->second;
        }
        room_grammars.push_back(std::make_shared<PFRRGrammar>(p_up, 1, 9, max_room, w));
    }
    return {std::move(room_grammars), ExplicitFloorGrammar(has_separate_ground_floor)};
}

// ---------------------------------------------------------------------------
// 4. Multi-grammar sequential Bayesian / SPRT floor reasoner
// ---------------------------------------------------------------------------

struct SignRecord {
    std::string text;
    std::string sign_type;  // "ROOM" or "EXPLICIT"
    std::optional<std::array<double, 2>> odom_xy;
    std::optional<double> odom_z;
    std::optional<double> z_height_m;
    bool transit_only = false;
    int observations = 1;
    std::optional<double> first_timestamp;
    std::optional<double> last_timestamp;
};

struct TransitHint {
    std::string text;
    std::string sign_type;
    std::optional<double> odom_z;
    std::optional<double> timestamp;
};

struct StairsResetEvent {
    std::string event = "STAIRS_Z_RESET";
    int epoch = 0;
    double prev_z_m = 0.0;
    double new_z_m = 0.0;
    double dz_m = 0.0;
    std::string dir;
    std::optional<int> prev_locked_floor;
    std::vector<std::string> cleared_signs;
};

struct ReasonerStatus {
    std::string state;  // "PENDING", "PENDING_TRANSIT", or "LOCKED"
    int epoch = 0;
    std::optional<int> locked_floor;
    int best_floor_estimate = 0;
    double max_posterior = 0.0;
    std::vector<std::pair<int, double>> posterior_top3;
    std::map<int, double> floor_posterior;
    std::string inferred_grammar;
    std::vector<std::pair<std::string, double>> grammar_posterior_top3;
    std::map<std::string, double> grammar_posterior;
    std::vector<SignRecord> independent_signs;
    std::vector<std::string> independent_sign_texts;
    std::size_t num_independent_signs = 0;
    std::size_t num_room_signs = 0;
    std::size_t num_explicit_signs = 0;
    bool conflict_veto = false;
    std::vector<std::string> conflict_details;
    bool is_in_stair_transit = false;
    std::vector<TransitHint> transit_hints;
};

struct ReasonerConfig {
    int min_floor = -2;
    int max_floor = 35;
    bool include_zero_floor = false;
    int max_room = 40;
    double lock_posterior_thresh = 0.90;
    int min_independent_signs = 2;
    double min_sign_displacement_m = 0.45;
    double max_same_floor_dz_m = 2.2;
    double epsilon_outlier = 0.08;
    double uniform_vocab_size = 450.0;
    double wrong_dir_residual = 0.01;
    int max_ride_floor_delta = 12;
    bool has_separate_ground_floor = false;
};

class SPRTFloorReasoner {
public:
    explicit SPRTFloorReasoner(
        ReasonerConfig cfg,
        std::optional<int> f_prev = std::nullopt,
        std::string_view elevator_dir = "",
        const std::vector<std::string>& prev_floor_texts = {},
        std::optional<double> ride_duration_s = std::nullopt,
        const std::map<int, std::vector<std::string>>& cross_floor_history = {})
        : cfg_(cfg),
          suffix_cache_(cfg.max_room),
          uniform_base_(1.0 / cfg.uniform_vocab_size) {
        for (int f = cfg_.min_floor; f <= cfg_.max_floor; ++f) {
            if (cfg_.include_zero_floor || f != 0) {
                floor_to_idx_[f] = floors_.size();
                floors_.push_back(f);
            }
        }
        auto [rooms, exp_g] = build_default_grammars(
            cfg_.max_room, std::max(10, cfg_.max_floor),
            {"8", "6", "1", "2", "3", "5", "7", "9", "A", "B", "C", "D"},
            cfg_.has_separate_ground_floor);
        room_grammars_ = std::move(rooms);
        explicit_grammar_ = std::move(exp_g);
        reset(f_prev, elevator_dir, prev_floor_texts, ride_duration_s, cross_floor_history);
    }

    SPRTFloorReasoner() : SPRTFloorReasoner(ReasonerConfig{}) {}

    ReasonerStatus reset(
        std::optional<int> f_prev = std::nullopt,
        std::string_view elevator_dir = "",
        const std::vector<std::string>& prev_floor_texts = {},
        std::optional<double> ride_duration_s = std::nullopt,
        const std::map<int, std::vector<std::string>>& cross_floor_history = {}) {
        f_prev_ = f_prev;
        elevator_dir_ = detail::to_upper_ascii(detail::trim_ascii(elevator_dir));
        ride_duration_s_ = ride_duration_s;

        const std::vector<double> f_prior =
            build_floor_prior(f_prev_, elevator_dir_, ride_duration_s_);
        const std::vector<double> g_prior =
            build_grammar_prior(f_prev_, prev_floor_texts, cross_floor_history);

        const std::size_t n_f = floors_.size();
        const std::size_t n_g = room_grammars_.size();
        joint_posterior_.assign(n_f * n_g, 0.0);
        double total = 0.0;
        for (std::size_t i = 0; i < n_f; ++i) {
            for (std::size_t j = 0; j < n_g; ++j) {
                const double val = f_prior[i] * g_prior[j];
                joint_posterior_[i * n_g + j] = val;
                total += val;
            }
        }
        if (total > 0.0 && std::isfinite(total)) {
            for (double& v : joint_posterior_) {
                v /= total;
            }
        } else if (n_f * n_g > 0) {
            std::fill(joint_posterior_.begin(), joint_posterior_.end(),
                      1.0 / static_cast<double>(n_f * n_g));
        }

        signs_by_text_.clear();
        accepted_order_.clear();
        state_ = "PENDING";
        locked_floor_.reset();
        ++epoch_;
        conflict_veto_ = false;
        conflict_details_.clear();
        is_in_stair_transit_ = false;
        transit_hints_.clear();
        return get_status();
    }

    std::optional<StairsResetEvent> notify_odom_z(
        double odom_z, bool is_in_stair_transit = false) {
        if (!std::isfinite(odom_z)) {
            return std::nullopt;
        }
        is_in_stair_transit_ = is_in_stair_transit;
        std::optional<double> first_stale_z;
        for (const std::string& key : accepted_order_) {
            const auto& rec = signs_by_text_.at(key);
            if (rec.odom_z.has_value() &&
                std::abs(odom_z - *rec.odom_z) > cfg_.max_same_floor_dz_m) {
                first_stale_z = *rec.odom_z;
                break;
            }
        }
        if (first_stale_z.has_value()) {
            const double ref_z = *first_stale_z;
            const double dz_m = odom_z - ref_z;
            const std::vector<std::string> cleared = accepted_order_;
            const std::optional<int> prev_locked = locked_floor_;
            const std::string climb_dir = (dz_m > 0.0) ? "UP" : "DOWN";
            reset(prev_locked, prev_locked.has_value() ? std::string_view(climb_dir) : "");
            is_in_stair_transit_ = is_in_stair_transit;
            if (is_in_stair_transit_) {
                state_ = "PENDING_TRANSIT";
            }
            StairsResetEvent ev;
            ev.epoch = epoch_;
            ev.prev_z_m = ref_z;
            ev.new_z_m = odom_z;
            ev.dz_m = dz_m;
            ev.dir = climb_dir;
            ev.prev_locked_floor = prev_locked;
            ev.cleared_signs = cleared;
            return ev;
        }
        if (!is_in_stair_transit_ && state_ == "PENDING_TRANSIT") {
            state_ = "PENDING";
            check_lock_gate();
        } else if (is_in_stair_transit_ && state_ == "PENDING") {
            state_ = "PENDING_TRANSIT";
        }
        return std::nullopt;
    }

    ReasonerStatus update(
        std::string_view raw_text,
        std::optional<std::array<double, 2>> odom_xy = std::nullopt,
        std::optional<double> odom_z = std::nullopt,
        std::optional<double> z_height_m = std::nullopt,
        std::optional<double> timestamp = std::nullopt,
        bool is_in_stair_transit = false) {
        if (odom_xy.has_value() &&
            (!std::isfinite((*odom_xy)[0]) || !std::isfinite((*odom_xy)[1]))) {
            odom_xy.reset();
        }
        if (odom_z.has_value() && !std::isfinite(*odom_z)) {
            odom_z.reset();
        }
        if (z_height_m.has_value() && !std::isfinite(*z_height_m)) {
            z_height_m.reset();
        }
        if (timestamp.has_value() && !std::isfinite(*timestamp)) {
            timestamp.reset();
        }

        if (odom_z.has_value()) {
            notify_odom_z(*odom_z, is_in_stair_transit);
        } else {
            is_in_stair_transit_ = is_in_stair_transit;
            if (is_in_stair_transit_ && state_ == "PENDING") {
                state_ = "PENDING_TRANSIT";
            } else if (!is_in_stair_transit_ && state_ == "PENDING_TRANSIT") {
                state_ = "PENDING";
            }
        }

        const std::string norm_obs = normalize_sign_text(raw_text);
        if (norm_obs.empty()) {
            return get_status();
        }

        // 1. Lexical deduplication: update metadata in place without re-multiplying likelihood.
        if (auto it = signs_by_text_.find(norm_obs); it != signs_by_text_.end()) {
            SignRecord& rec = it->second;
            ++rec.observations;
            if (odom_xy.has_value()) {
                rec.odom_xy = odom_xy;
            }
            if (odom_z.has_value()) {
                rec.odom_z = odom_z;
            }
            if (z_height_m.has_value()) {
                rec.z_height_m = z_height_m;
            }
            if (timestamp.has_value()) {
                rec.last_timestamp = timestamp;
            }
            return get_status();
        }

        // 2. Odometry displacement gate for distinct physical signs.
        if (odom_xy.has_value() && cfg_.min_sign_displacement_m > 0.0) {
            for (const std::string& key : accepted_order_) {
                const auto& existing = signs_by_text_.at(key);
                if (existing.odom_xy.has_value()) {
                    const double dx = (*odom_xy)[0] - (*existing.odom_xy)[0];
                    const double dy = (*odom_xy)[1] - (*existing.odom_xy)[1];
                    if (std::hypot(dx, dy) < cfg_.min_sign_displacement_m) {
                        return get_status();
                    }
                }
            }
        }

        // 3. Accept independent sign and apply joint Bayesian posterior update.
        const std::string sign_type = classify_sign_type(norm_obs);
        SignRecord rec;
        rec.text = norm_obs;
        rec.sign_type = sign_type;
        rec.odom_xy = odom_xy;
        rec.odom_z = odom_z;
        rec.z_height_m = z_height_m;
        rec.transit_only = is_in_stair_transit_;
        rec.observations = 1;
        rec.first_timestamp = timestamp;
        rec.last_timestamp = timestamp;
        signs_by_text_.emplace(norm_obs, rec);
        accepted_order_.push_back(norm_obs);
        if (is_in_stair_transit_) {
            transit_hints_.push_back({norm_obs, sign_type, odom_z, timestamp});
        }

        const std::vector<double> like_mat = compute_likelihood_matrix(norm_obs, sign_type);
        double total = 0.0;
        for (std::size_t i = 0; i < joint_posterior_.size(); ++i) {
            joint_posterior_[i] *= like_mat[i];
            total += joint_posterior_[i];
        }
        if (total > 0.0 && std::isfinite(total)) {
            for (double& v : joint_posterior_) {
                v /= total;
            }
        } else if (!joint_posterior_.empty()) {
            std::fill(joint_posterior_.begin(), joint_posterior_.end(),
                      1.0 / static_cast<double>(joint_posterior_.size()));
        }

        // 4. Conflict veto and deferred binding lock gate.
        check_lock_gate();
        return get_status();
    }

    int epoch() const noexcept { return epoch_; }
    const std::string& state() const noexcept { return state_; }
    std::optional<int> locked_floor() const noexcept { return locked_floor_; }
    const std::vector<int>& floors() const noexcept { return floors_; }

    std::map<int, double> get_floor_posterior() const {
        const std::vector<double> fp = marginal_floor_posterior();
        std::map<int, double> out;
        for (std::size_t i = 0; i < floors_.size(); ++i) {
            out[floors_[i]] = fp[i];
        }
        return out;
    }

    std::map<std::string, double> get_grammar_posterior() const {
        const std::vector<double> gp = marginal_grammar_posterior();
        std::map<std::string, double> out;
        for (std::size_t j = 0; j < room_grammars_.size(); ++j) {
            out[std::string(room_grammars_[j]->name())] = gp[j];
        }
        return out;
    }

    ReasonerStatus get_status() const {
        const std::vector<double> fp = marginal_floor_posterior();
        const std::vector<double> gp = marginal_grammar_posterior();

        std::vector<std::size_t> f_idx(floors_.size());
        std::iota(f_idx.begin(), f_idx.end(), 0);
        std::stable_sort(f_idx.begin(), f_idx.end(),
                         [&](std::size_t a, std::size_t b) { return fp[a] > fp[b]; });

        std::vector<std::size_t> g_idx(room_grammars_.size());
        std::iota(g_idx.begin(), g_idx.end(), 0);
        std::stable_sort(g_idx.begin(), g_idx.end(),
                         [&](std::size_t a, std::size_t b) { return gp[a] > gp[b]; });

        ReasonerStatus st;
        st.state = state_;
        st.epoch = epoch_;
        st.locked_floor = locked_floor_;
        if (!f_idx.empty()) {
            st.best_floor_estimate = floors_[f_idx[0]];
            st.max_posterior = fp[f_idx[0]];
            for (std::size_t k = 0; k < std::min<std::size_t>(3, f_idx.size()); ++k) {
                st.posterior_top3.emplace_back(floors_[f_idx[k]], fp[f_idx[k]]);
            }
        }
        for (std::size_t i = 0; i < floors_.size(); ++i) {
            st.floor_posterior[floors_[i]] = fp[i];
        }
        for (std::size_t k = 0; k < std::min<std::size_t>(3, g_idx.size()); ++k) {
            st.grammar_posterior_top3.emplace_back(
                std::string(room_grammars_[g_idx[k]]->name()), gp[g_idx[k]]);
        }
        for (std::size_t j = 0; j < room_grammars_.size(); ++j) {
            st.grammar_posterior[std::string(room_grammars_[j]->name())] = gp[j];
        }

        for (const std::string& key : accepted_order_) {
            const auto& rec = signs_by_text_.at(key);
            st.independent_signs.push_back(rec);
            st.independent_sign_texts.push_back(rec.text);
            if (rec.sign_type == "ROOM") {
                ++st.num_room_signs;
            } else {
                ++st.num_explicit_signs;
            }
        }
        st.num_independent_signs = st.independent_signs.size();
        if (st.num_explicit_signs > 0 && st.num_room_signs == 0) {
            st.inferred_grammar = std::string(explicit_grammar_.name());
        } else if (!st.grammar_posterior_top3.empty()) {
            st.inferred_grammar = st.grammar_posterior_top3[0].first;
        }
        st.conflict_veto = conflict_veto_;
        st.conflict_details = conflict_details_;
        st.is_in_stair_transit = is_in_stair_transit_;
        st.transit_hints = transit_hints_;
        return st;
    }

private:
    int floor_steps(int f_target, int f_origin) const {
        const auto it_t = floor_to_idx_.find(f_target);
        const auto it_o = floor_to_idx_.find(f_origin);
        if (it_t == floor_to_idx_.end() || it_o == floor_to_idx_.end()) {
            return f_target - f_origin;
        }
        return static_cast<int>(it_t->second) - static_cast<int>(it_o->second);
    }

    std::vector<double> build_floor_prior(
        std::optional<int> f_prev,
        const std::string& elevator_dir,
        std::optional<double> ride_duration_s) const {
        const std::size_t n_f = floors_.size();
        if (n_f == 0) {
            return {};
        }
        if (!f_prev.has_value() || floor_to_idx_.find(*f_prev) == floor_to_idx_.end()) {
            return std::vector<double>(n_f, 1.0 / static_cast<double>(n_f));
        }

        std::vector<double> deltas(n_f, 0.0);
        for (std::size_t i = 0; i < n_f; ++i) {
            deltas[i] = static_cast<double>(floor_steps(floors_[i], *f_prev));
        }

        if (elevator_dir == "UP" || elevator_dir == "DOWN") {
            std::vector<double> fwd_w(n_f, 0.0);
            std::vector<bool> is_fwd(n_f, false);
            double fwd_sum = 0.0;
            std::size_t same_count = 0;
            std::size_t strict_bwd_count = 0;
            std::size_t bwd_count = 0;

            for (std::size_t i = 0; i < n_f; ++i) {
                const bool fwd = (elevator_dir == "UP") ? (deltas[i] > 0.0) : (deltas[i] < 0.0);
                is_fwd[i] = fwd;
                const double abs_d = std::abs(deltas[i]);
                if (fwd) {
                    if (abs_d <= static_cast<double>(cfg_.max_ride_floor_delta)) {
                        if (ride_duration_s.has_value() && *ride_duration_s > 0.0 &&
                            std::isfinite(*ride_duration_s)) {
                            const double est_steps = std::clamp(
                                (*ride_duration_s - 2.0) / 3.0, 1.0,
                                static_cast<double>(cfg_.max_ride_floor_delta));
                            const double z = (abs_d - est_steps) / 2.4;
                            fwd_w[i] = std::exp(-0.5 * z * z);
                        } else {
                            fwd_w[i] = std::exp(-(abs_d - 1.0) / 3.2);
                        }
                    } else {
                        fwd_w[i] = 0.002 * std::exp(
                                               -(abs_d - static_cast<double>(cfg_.max_ride_floor_delta)) /
                                               4.0);
                    }
                    fwd_sum += fwd_w[i];
                } else {
                    ++bwd_count;
                    if (deltas[i] == 0.0) {
                        ++same_count;
                    } else {
                        ++strict_bwd_count;
                    }
                }
            }
            if (fwd_sum <= 0.0) {
                return std::vector<double>(n_f, 1.0 / static_cast<double>(n_f));
            }
            std::vector<double> bwd_w(n_f, 0.0);
            if (same_count > 0 && strict_bwd_count > 0) {
                for (std::size_t i = 0; i < n_f; ++i) {
                    if (!is_fwd[i]) {
                        bwd_w[i] = (deltas[i] == 0.0)
                                       ? (0.7 * cfg_.wrong_dir_residual)
                                       : ((0.3 * cfg_.wrong_dir_residual) /
                                          static_cast<double>(strict_bwd_count));
                    }
                }
            } else if (bwd_count > 0) {
                for (std::size_t i = 0; i < n_f; ++i) {
                    if (!is_fwd[i]) {
                        bwd_w[i] = cfg_.wrong_dir_residual / static_cast<double>(bwd_count);
                    }
                }
            }
            const double bwd_mass = std::accumulate(bwd_w.begin(), bwd_w.end(), 0.0);
            std::vector<double> prior(n_f, 0.0);
            double p_sum = 0.0;
            for (std::size_t i = 0; i < n_f; ++i) {
                prior[i] = bwd_w[i] + (1.0 - bwd_mass) * (fwd_w[i] / fwd_sum);
                p_sum += prior[i];
            }
            for (double& p : prior) {
                p /= p_sum;
            }
            return prior;
        }

        // Known previous floor, unknown direction: symmetric decay around f_prev.
        std::vector<double> w(n_f, 0.0);
        double w_sum = 0.0;
        for (std::size_t i = 0; i < n_f; ++i) {
            const double abs_d = std::abs(deltas[i]);
            if (abs_d == 0.0) {
                w[i] = 0.05;
            } else if (abs_d <= static_cast<double>(cfg_.max_ride_floor_delta)) {
                w[i] = std::exp(-(abs_d - 1.0) / 3.5);
            } else {
                w[i] = 0.002;
            }
            w_sum += w[i];
        }
        for (double& v : w) {
            v /= w_sum;
        }
        return w;
    }

    std::vector<double> build_grammar_prior(
        std::optional<int> f_prev,
        const std::vector<std::string>& prev_floor_texts,
        const std::map<int, std::vector<std::string>>& cross_floor_history) const {
        const std::size_t n_g = room_grammars_.size();
        std::vector<double> g_prior(n_g, 0.0);
        double g_sum = 0.0;
        for (std::size_t j = 0; j < n_g; ++j) {
            g_prior[j] = std::max(1e-6, room_grammars_[j]->prior_weight());
            g_sum += g_prior[j];
        }
        for (double& v : g_prior) {
            v /= g_sum;
        }

        std::vector<std::pair<std::optional<int>, std::string>> history;
        for (const auto& [flr, texts] : cross_floor_history) {
            for (const auto& t : texts) {
                const std::string nt = normalize_sign_text(t);
                if (!nt.empty()) {
                    history.emplace_back(flr, nt);
                }
            }
        }
        for (const auto& t : prev_floor_texts) {
            const std::string nt = normalize_sign_text(t);
            if (!nt.empty()) {
                history.emplace_back(f_prev, nt);
            }
        }
        if (history.empty()) {
            return g_prior;
        }

        const double eps = cfg_.epsilon_outlier;
        for (const auto& [hist_floor, nt] : history) {
            if (explicit_grammar_.exact_parse_floor(nt).has_value()) {
                continue;
            }
            double s = 0.0;
            for (std::size_t j = 0; j < n_g; ++j) {
                double l_conf = 0.0;
                if (hist_floor.has_value()) {
                    l_conf = room_grammars_[j]->confusion_likelihood(
                        nt, *hist_floor, suffix_cache_);
                } else {
                    for (int fl : floors_) {
                        l_conf += room_grammars_[j]->confusion_likelihood(nt, fl, suffix_cache_);
                    }
                    if (!floors_.empty()) {
                        l_conf /= static_cast<double>(floors_.size());
                    }
                }
                const double g_like = (1.0 - eps) * l_conf + eps * uniform_base_;
                g_prior[j] *= g_like;
                s += g_prior[j];
            }
            if (s > 0.0 && std::isfinite(s)) {
                for (double& v : g_prior) {
                    v /= s;
                }
            } else {
                std::fill(g_prior.begin(), g_prior.end(), 1.0 / static_cast<double>(n_g));
            }
        }
        return g_prior;
    }

    std::string classify_sign_type(std::string_view norm_obs) const {
        if (explicit_grammar_.exact_parse_floor(norm_obs).has_value()) {
            return "EXPLICIT";
        }
        if (norm_obs.size() <= 3 && !detail::all_ascii_digits(norm_obs)) {
            for (char ch : norm_obs) {
                if (ch == 'F' || ch == 'L' || ch == 'G') {
                    return "EXPLICIT";
                }
            }
        }
        if (norm_obs.size() == 2 && norm_obs[0] == 'B' && norm_obs[1] >= '1' &&
            norm_obs[1] <= '5') {
            return "EXPLICIT";
        }
        return "ROOM";
    }

    std::vector<double> compute_likelihood_matrix(
        std::string_view norm_obs, std::string_view sign_type) const {
        const std::size_t n_f = floors_.size();
        const std::size_t n_g = room_grammars_.size();
        const double eps = cfg_.epsilon_outlier;
        std::vector<double> l_mat(n_f * n_g, 0.0);

        if (sign_type == "EXPLICIT") {
            for (std::size_t i = 0; i < n_f; ++i) {
                const double exp_l =
                    explicit_grammar_.confusion_likelihood(norm_obs, floors_[i], suffix_cache_);
                const double like = (1.0 - eps) * (0.25 * exp_l) + eps * uniform_base_;
                for (std::size_t j = 0; j < n_g; ++j) {
                    l_mat[i * n_g + j] = like;
                }
            }
            return l_mat;
        }

        for (std::size_t i = 0; i < n_f; ++i) {
            const double exp_l =
                0.08 * explicit_grammar_.confusion_likelihood(norm_obs, floors_[i], suffix_cache_);
            for (std::size_t j = 0; j < n_g; ++j) {
                const double room_l =
                    room_grammars_[j]->confusion_likelihood(norm_obs, floors_[i], suffix_cache_);
                l_mat[i * n_g + j] = (1.0 - eps) * std::max(room_l, exp_l) + eps * uniform_base_;
            }
        }
        return l_mat;
    }

    std::pair<bool, std::vector<std::string>> detect_conflicts() const {
        std::vector<std::pair<std::string, int>> exp_floors;
        std::vector<std::string> room_texts;
        for (const std::string& key : accepted_order_) {
            const auto& rec = signs_by_text_.at(key);
            if (rec.sign_type == "EXPLICIT") {
                if (auto fe = explicit_grammar_.exact_parse_floor(rec.text); fe.has_value()) {
                    exp_floors.emplace_back(rec.text, *fe);
                }
            } else {
                room_texts.push_back(rec.text);
            }
        }

        std::vector<std::string> conflicts;
        for (std::size_t i = 0; i < exp_floors.size(); ++i) {
            for (std::size_t j = i + 1; j < exp_floors.size(); ++j) {
                if (exp_floors[i].second != exp_floors[j].second) {
                    conflicts.push_back(
                        exp_floors[i].first + "(" + std::to_string(exp_floors[i].second) +
                        "F)!=" + exp_floors[j].first + "(" +
                        std::to_string(exp_floors[j].second) + "F)");
                }
            }
        }
        for (const auto& [exp_txt, f_exp] : exp_floors) {
            for (const auto& r_txt : room_texts) {
                std::vector<std::pair<std::string_view, int>> parsed;
                bool matched = false;
                for (const auto& g : room_grammars_) {
                    if (auto fg = g->exact_parse_floor(r_txt); fg.has_value()) {
                        parsed.emplace_back(g->name(), *fg);
                        if (*fg == f_exp) {
                            matched = true;
                        }
                    }
                }
                if (parsed.empty() || matched) {
                    continue;
                }
                std::string desc = std::string(parsed[0].first) + ":" +
                                   std::to_string(parsed[0].second) + "F";
                if (parsed.size() >= 2) {
                    desc += "/" + std::string(parsed[1].first) + ":" +
                            std::to_string(parsed[1].second) + "F";
                }
                conflicts.push_back(
                    exp_txt + "(" + std::to_string(f_exp) + "F)!=" + r_txt + "(" + desc + ")");
            }
        }
        return {!conflicts.empty(), std::move(conflicts)};
    }

    void check_lock_gate() {
        if (state_ == "LOCKED") {
            return;
        }
        auto [has_conflict, conflicts] = detect_conflicts();
        conflict_veto_ = has_conflict;
        conflict_details_ = std::move(conflicts);
        if (is_in_stair_transit_) {
            state_ = "PENDING_TRANSIT";
            return;
        }
        if (has_conflict) {
            state_ = "PENDING";
            return;
        }

        const std::vector<double> fp = marginal_floor_posterior();
        if (fp.empty()) {
            return;
        }
        std::size_t best_idx = 0;
        for (std::size_t i = 1; i < fp.size(); ++i) {
            if (fp[i] > fp[best_idx]) {
                best_idx = i;
            }
        }
        const double max_p = fp[best_idx];

        const int n_total = static_cast<int>(signs_by_text_.size());
        int n_room = 0;
        int n_exp = 0;
        for (const auto& [k, rec] : signs_by_text_) {
            if (rec.sign_type == "ROOM") {
                ++n_room;
            } else {
                ++n_exp;
            }
        }
        const bool enough_signs =
            (n_total >= cfg_.min_independent_signs) ||
            (n_exp >= 1 && n_room >= 1 && cfg_.min_independent_signs <= 2);
        if (max_p >= cfg_.lock_posterior_thresh && enough_signs) {
            state_ = "LOCKED";
            locked_floor_ = floors_[best_idx];
        }
    }

    std::vector<double> marginal_floor_posterior() const {
        const std::size_t n_f = floors_.size();
        const std::size_t n_g = room_grammars_.size();
        std::vector<double> fp(n_f, 0.0);
        for (std::size_t i = 0; i < n_f; ++i) {
            double s = 0.0;
            for (std::size_t j = 0; j < n_g; ++j) {
                s += joint_posterior_[i * n_g + j];
            }
            fp[i] = s;
        }
        return fp;
    }

    std::vector<double> marginal_grammar_posterior() const {
        const std::size_t n_f = floors_.size();
        const std::size_t n_g = room_grammars_.size();
        std::vector<double> gp(n_g, 0.0);
        for (std::size_t j = 0; j < n_g; ++j) {
            double s = 0.0;
            for (std::size_t i = 0; i < n_f; ++i) {
                s += joint_posterior_[i * n_g + j];
            }
            gp[j] = s;
        }
        return gp;
    }

    ReasonerConfig cfg_;
    RoomSuffixCache suffix_cache_;
    double uniform_base_;
    std::vector<int> floors_;
    std::unordered_map<int, std::size_t> floor_to_idx_;
    std::vector<std::shared_ptr<GrammarPlugin>> room_grammars_;
    ExplicitFloorGrammar explicit_grammar_;

    std::optional<int> f_prev_;
    std::string elevator_dir_;
    std::optional<double> ride_duration_s_;

    std::vector<double> joint_posterior_;
    std::unordered_map<std::string, SignRecord> signs_by_text_;
    std::vector<std::string> accepted_order_;
    std::string state_ = "PENDING";
    std::optional<int> locked_floor_;
    int epoch_ = 0;
    bool conflict_veto_ = false;
    std::vector<std::string> conflict_details_;
    bool is_in_stair_transit_ = false;
    std::vector<TransitHint> transit_hints_;
};

}  // namespace floor_core
