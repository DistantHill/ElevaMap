"""Pluggable-Grammar Sequential Bayesian / SPRT Floor Reasoner.

Maintains a joint posterior distribution P(Floor F, Grammar G | observations)
with:
  1. Pluggable architectural naming grammars:
     - F_RR: 3-digit standard room numbers (101..940)
     - FF_RR: 4-digit high-rise room numbers (1001..3540)
     - P_F_RR(prefix): Building/auspicious prefixed room numbers (8101, 6203, A201)
     - EXPLICIT: Explicit floor plaques (B2, B1, G, L1, 2F, 3F, 二层, etc.)
  2. Elevator kinematics & cross-floor memory prior:
     - Directional step decay from F_prev + elevator_dir in {'UP', 'DOWN', None}
       with residual wrong-direction floor mass (epsilon_dir = 0.01) and
       ride-duration bounded horizon (|Delta F| <= 12).
     - Cross-floor prefix/grammar memory from prev_floor_texts (e.g. seeing
       ["8101", "8102"] on 1F elevates P_F_RR(prefix='8') prior via Bayes update).
  3. Robust character-confusion likelihood model:
     - P(obs | F, G) = (1 - eps) * L_confusion(obs | F, G) + eps * U
       using an empirical OCR character confusion matrix rather than raw
       uncalibrated neural OCR confidence scores.
  4. Spatial + lexical deduplication & deferred submap binding gate:
     - Repeated views of the same normalized text update its metadata in-place
       without re-multiplying likelihood or inflating independent sign counts.
     - Distinct physical signs require robot odometry displacement >= 0.45 m
       when odometry is supplied, preventing single-sign OCR flicker from
       double-counting.
     - Commits locked_floor ONLY when max_f P(F=f) >= 0.90 AND
       num_independent_signs >= 2 (either >=2 room signs, >=2 explicit signs,
       or >=1 explicit floor sign + >=1 room sign).
"""

from __future__ import annotations

import abc
import math
import re
from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

# Empirical single-character OCR confusion table: P(observed_char | true_char)
# Off-diagonal entries sum to <= 0.06; exact match receives the remainder (~0.93-0.95).
_RAW_CHAR_CONFUSIONS: Dict[str, Dict[str, float]] = {
    "0": {"O": 0.025, "D": 0.010, "Q": 0.008, "8": 0.008, "6": 0.007},
    "1": {"I": 0.022, "L": 0.015, "7": 0.015, "4": 0.004},
    "2": {"Z": 0.020, "7": 0.012, "3": 0.012, "8": 0.005},
    "3": {"8": 0.022, "2": 0.012, "9": 0.010, "5": 0.008},
    "4": {"A": 0.018, "9": 0.010, "1": 0.010},
    "5": {"S": 0.022, "6": 0.015, "3": 0.010, "8": 0.006},
    "6": {"8": 0.018, "G": 0.015, "5": 0.012, "0": 0.010},
    "7": {"1": 0.020, "2": 0.012, "T": 0.008},
    "8": {"B": 0.022, "3": 0.020, "6": 0.012, "0": 0.008, "9": 0.008},
    "9": {"8": 0.015, "4": 0.010, "3": 0.010, "G": 0.005},
    "A": {"4": 0.025, "8": 0.008, "H": 0.008},
    "B": {"8": 0.035, "6": 0.010, "D": 0.008, "R": 0.006},
    "C": {"G": 0.015, "0": 0.010, "O": 0.010},
    "D": {"0": 0.025, "O": 0.020, "B": 0.010},
    "E": {"F": 0.025, "B": 0.010, "8": 0.006},
    "F": {"E": 0.025, "P": 0.012, "T": 0.006},
    "G": {"6": 0.030, "C": 0.015, "0": 0.010},
    "L": {"1": 0.028, "I": 0.018},
}

_CHINESE_FLOOR_MAP: Dict[str, int] = {
    "地下三层": -3,
    "负三层": -3,
    "地下二层": -2,
    "负二层": -2,
    "地下一层": -1,
    "负一层": -1,
    "首层": 1,
    "一层": 1,
    "二层": 2,
    "三层": 3,
    "四层": 4,
    "五层": 5,
    "六层": 6,
    "七层": 7,
    "八层": 8,
    "九层": 9,
    "十层": 10,
    "十一层": 11,
    "十二层": 12,
}


def normalize_sign_text(raw_text: str) -> str:
    """Normalize raw OCR doorplate/floor text while preserving floor semantics."""
    if not raw_text:
        return ""
    s = raw_text.strip().upper()
    for ch_key, floor_val in _CHINESE_FLOOR_MAP.items():
        if s == ch_key:
            return f"B{abs(floor_val)}" if floor_val < 0 else f"{floor_val}F"
    m_cn_num = re.fullmatch(r"(-?\d+)\s*层", s)
    if m_cn_num:
        val = int(m_cn_num.group(1))
        if val < 0:
            return f"B{abs(val)}"
        if val > 0:
            return f"{val}F"
    # Normalize common punctuation between prefix and digits (e.g., "A-201" -> "A201", "-1F" kept)
    s = re.sub(r"[\s_·•\.]+", "", s)
    if re.fullmatch(r"[A-Z0-9]-[0-9]{3,4}", s):
        s = s.replace("-", "")
    return s


def char_confusion_prob(obs_ch: str, true_ch: str, residual: float = 0.0004) -> float:
    """Empirical single-character OCR observation probability P(obs_ch | true_ch)."""
    row = _RAW_CHAR_CONFUSIONS.get(true_ch)
    if obs_ch == true_ch:
        off_diag = sum(row.values()) if row else 0.03
        return max(0.85, 1.0 - off_diag - 0.01)
    if row and obs_ch in row:
        return row[obs_ch]
    return residual


def string_confusion_prob(obs: str, target: str, indel_prob: float = 0.003) -> float:
    """Compute P_OCR(obs | target) allowing substitutions and 1-char insertion/deletion."""
    if not obs or not target:
        return 0.0
    len_o, len_t = len(obs), len(target)
    if len_o == len_t:
        p = 1.0
        for co, ct in zip(obs, target):
            p *= char_confusion_prob(co, ct)
        return p
    if len_o == len_t - 1:
        # Single character deletion from target
        best = 0.0
        for skip_idx in range(len_t):
            sub_t = target[:skip_idx] + target[skip_idx + 1 :]
            p = indel_prob
            for co, ct in zip(obs, sub_t):
                p *= char_confusion_prob(co, ct)
            if p > best:
                best = p
        return best
    if len_o == len_t + 1:
        # Single spurious character insertion into obs
        best = 0.0
        for skip_idx in range(len_o):
            sub_o = obs[:skip_idx] + obs[skip_idx + 1 :]
            p = indel_prob
            for co, ct in zip(sub_o, target):
                p *= char_confusion_prob(co, ct)
            if p > best:
                best = p
        return best
    return 0.0


class _RoomSuffixCache:
    """Fast memoized average confusion likelihood over valid 2-digit room suffixes 01..max_room."""

    def __init__(self, max_room: int = 40) -> None:
        self.max_room = max_room
        self.suffixes: Tuple[str, ...] = tuple(f"{r:02d}" for r in range(1, max_room + 1))
        self._cache: Dict[str, float] = {}

    def mean_prob(self, obs_suffix: str) -> float:
        cached = self._cache.get(obs_suffix)
        if cached is not None:
            return cached
        if len(obs_suffix) != 2:
            total = sum(string_confusion_prob(obs_suffix, s) for s in self.suffixes)
        else:
            c0, c1 = obs_suffix[0], obs_suffix[1]
            total = 0.0
            for s in self.suffixes:
                total += char_confusion_prob(c0, s[0]) * char_confusion_prob(c1, s[1])
        val = total / float(len(self.suffixes))
        if len(self._cache) < 4096:
            self._cache[obs_suffix] = val
        return val


class GrammarPlugin(abc.ABC):
    """Abstract base class for pluggable architectural sign naming grammars."""

    name: str
    family: str
    prior_weight: float
    is_room_grammar: bool = True

    @abc.abstractmethod
    def confusion_likelihood(
        self, norm_obs: str, floor: int, suffix_cache: _RoomSuffixCache
    ) -> float:
        """Return L_confusion(norm_obs | floor, self) in [0, 1]."""

    @abc.abstractmethod
    def exact_parse_floor(self, norm_obs: str) -> Optional[int]:
        """Return deterministic floor integer if norm_obs exactly matches this grammar, else None."""


class FRRGrammar(GrammarPlugin):
    """Standard 3-digit room grammar F_RR (101..940)."""

    def __init__(
        self, min_floor: int = 1, max_floor: int = 9, max_room: int = 40, prior_weight: float = 0.42
    ) -> None:
        self.name = "F_RR"
        self.family = "F_RR"
        self.min_floor = min_floor
        self.max_floor = max_floor
        self.max_room = max_room
        self.prior_weight = prior_weight
        self.is_room_grammar = True

    def exact_parse_floor(self, norm_obs: str) -> Optional[int]:
        if len(norm_obs) == 3 and norm_obs.isdigit():
            f = int(norm_obs[0])
            r = int(norm_obs[1:])
            if self.min_floor <= f <= self.max_floor and 1 <= r <= self.max_room:
                return f
        return None

    def confusion_likelihood(
        self, norm_obs: str, floor: int, suffix_cache: _RoomSuffixCache
    ) -> float:
        if not (self.min_floor <= floor <= self.max_floor):
            return 0.0
        f_str = str(floor)
        n = len(norm_obs)
        if n == 3:
            return char_confusion_prob(norm_obs[0], f_str) * suffix_cache.mean_prob(norm_obs[1:])
        if n in (2, 4):
            # Allow 1-char insertion/deletion fallback
            p_f = char_confusion_prob(norm_obs[0], f_str)
            p_r = suffix_cache.mean_prob(norm_obs[1:])
            alt = 0.0
            if n == 4:
                # Spurious leading char before F_RR
                alt = 0.003 * char_confusion_prob(norm_obs[1], f_str) * suffix_cache.mean_prob(norm_obs[2:])
            return max(p_f * p_r, alt)
        return 0.0


class FFRRGrammar(GrammarPlugin):
    """4-digit high-rise room grammar FF_RR (1001..3540)."""

    def __init__(
        self,
        min_floor: int = 10,
        max_floor: int = 35,
        max_room: int = 40,
        prior_weight: float = 0.23,
    ) -> None:
        self.name = "FF_RR"
        self.family = "FF_RR"
        self.min_floor = min_floor
        self.max_floor = max_floor
        self.max_room = max_room
        self.prior_weight = prior_weight
        self.is_room_grammar = True

    def exact_parse_floor(self, norm_obs: str) -> Optional[int]:
        if len(norm_obs) == 4 and norm_obs.isdigit():
            f = int(norm_obs[:2])
            r = int(norm_obs[2:])
            if self.min_floor <= f <= self.max_floor and 1 <= r <= self.max_room:
                return f
        return None

    def confusion_likelihood(
        self, norm_obs: str, floor: int, suffix_cache: _RoomSuffixCache
    ) -> float:
        if not (self.min_floor <= floor <= self.max_floor):
            return 0.0
        ff = f"{floor:02d}"
        n = len(norm_obs)
        if n == 4:
            p_ff = char_confusion_prob(norm_obs[0], ff[0]) * char_confusion_prob(norm_obs[1], ff[1])
            return p_ff * suffix_cache.mean_prob(norm_obs[2:])
        if n in (3, 5):
            # 1-char indel on prefix or suffix
            p1 = string_confusion_prob(norm_obs[:2], ff) * suffix_cache.mean_prob(norm_obs[2:])
            p2 = (
                string_confusion_prob(norm_obs[:-2], ff) * suffix_cache.mean_prob(norm_obs[-2:])
                if len(norm_obs) >= 3
                else 0.0
            )
            return max(p1, p2)
        return 0.0


class PFRRGrammar(GrammarPlugin):
    """Prefixed room grammar P_F_RR (e.g., 8101, 6203, A201) for a specific prefix P."""

    def __init__(
        self,
        prefix: str,
        min_floor: int = 1,
        max_floor: int = 9,
        max_room: int = 40,
        prior_weight: float = 0.03,
    ) -> None:
        self.prefix = prefix.upper()
        self.name = f"P_F_RR({self.prefix})"
        self.family = "P_F_RR"
        self.min_floor = min_floor
        self.max_floor = max_floor
        self.max_room = max_room
        self.prior_weight = prior_weight
        self.is_room_grammar = True

    def exact_parse_floor(self, norm_obs: str) -> Optional[int]:
        if len(norm_obs) == 4 and norm_obs[0] == self.prefix and norm_obs[1:].isdigit():
            f = int(norm_obs[1])
            r = int(norm_obs[2:])
            if self.min_floor <= f <= self.max_floor and 1 <= r <= self.max_room:
                return f
        return None

    def confusion_likelihood(
        self, norm_obs: str, floor: int, suffix_cache: _RoomSuffixCache
    ) -> float:
        if not (self.min_floor <= floor <= self.max_floor):
            return 0.0
        pf = f"{self.prefix}{floor}"
        n = len(norm_obs)
        if n == 4:
            p_pf = char_confusion_prob(norm_obs[0], pf[0]) * char_confusion_prob(norm_obs[1], pf[1])
            return p_pf * suffix_cache.mean_prob(norm_obs[2:])
        if n in (3, 5):
            p1 = string_confusion_prob(norm_obs[:2], pf) * suffix_cache.mean_prob(norm_obs[2:])
            p2 = (
                string_confusion_prob(norm_obs[:-2], pf) * suffix_cache.mean_prob(norm_obs[-2:])
                if len(norm_obs) >= 3
                else 0.0
            )
            return max(p1, p2)
        return 0.0


class ExplicitFloorGrammar(GrammarPlugin):
    """Explicit floor plaque grammar (B2, B1, G, GF, L1, L2, 1F, 2F, 3F, F1..F35)."""

    def __init__(
        self,
        has_separate_ground_floor: bool = False,
        prior_weight: float = 0.15,
    ) -> None:
        self.name = "EXPLICIT"
        self.family = "EXPLICIT"
        self.has_separate_ground_floor = has_separate_ground_floor
        self.prior_weight = prior_weight
        self.is_room_grammar = False

    def tokens_for_floor(self, floor: int) -> Tuple[str, ...]:
        if floor < 0:
            b = abs(floor)
            return (f"B{b}", f"LG{b}", f"-{b}F")
        if floor == 0:
            return ("G", "GF", "0F")
        if self.has_separate_ground_floor:
            if floor == 1:
                return ("G", "GF", "G1")
            lvl = floor - 1
            return (f"L{lvl}", f"{lvl}F", f"F{lvl}")
        if floor == 1:
            return ("1F", "F1", "L1", "G", "GF", "G1")
        return (f"{floor}F", f"F{floor}", f"L{floor}")

    def exact_parse_floor(self, norm_obs: str) -> Optional[int]:
        if not norm_obs:
            return None
        if norm_obs in ("G", "GF", "G1"):
            return 1
        m_b = re.fullmatch(r"(?:B|LG)([1-5])", norm_obs)
        if m_b:
            return -int(m_b.group(1))
        m_neg = re.fullmatch(r"-([1-5])F", norm_obs)
        if m_neg:
            return -int(m_neg.group(1))
        m_f = re.fullmatch(r"(?:([1-9]\d?)F|F([1-9]\d?)|L([1-9]\d?))", norm_obs)
        if m_f:
            val = int(next(g for g in m_f.groups() if g is not None))
            return val + 1 if self.has_separate_ground_floor else val
        return None

    def confusion_likelihood(
        self, norm_obs: str, floor: int, suffix_cache: _RoomSuffixCache
    ) -> float:
        if len(norm_obs) > 4:
            return 0.0
        tokens = self.tokens_for_floor(floor)
        if not tokens:
            return 0.0
        # Evaluate best matching explicit form for this floor (since a building picks one convention)
        return max(string_confusion_prob(norm_obs, tok, indel_prob=0.001) for tok in tokens)


def build_default_grammars(
    max_room: int = 40,
    ff_max_floor: int = 35,
    prefixes: Sequence[str] = ("8", "6", "1", "2", "3", "5", "7", "9", "A", "B", "C", "D"),
    has_separate_ground_floor: bool = False,
) -> Tuple[List[GrammarPlugin], ExplicitFloorGrammar]:
    """Build default room grammar hypotheses plus the explicit floor plaque grammar."""
    # Common architectural prefixes ('8', '6', 'A', 'B', '1', '2', '3') share 0.35 total prior mass
    prefix_weights: Dict[str, float] = {
        "8": 0.065,
        "6": 0.045,
        "A": 0.035,
        "B": 0.030,
        "1": 0.030,
        "2": 0.030,
        "3": 0.030,
    }
    default_p_weight = 0.017
    room_grammars: List[GrammarPlugin] = [
        FRRGrammar(min_floor=1, max_floor=9, max_room=max_room, prior_weight=0.42),
        FFRRGrammar(min_floor=10, max_floor=ff_max_floor, max_room=max_room, prior_weight=0.23),
    ]
    for p in prefixes:
        p_up = p.upper()
        room_grammars.append(
            PFRRGrammar(
                prefix=p_up,
                min_floor=1,
                max_floor=9,
                max_room=max_room,
                prior_weight=prefix_weights.get(p_up, default_p_weight),
            )
        )
    explicit = ExplicitFloorGrammar(has_separate_ground_floor=has_separate_ground_floor)
    return room_grammars, explicit


@dataclass
class SignRecord:
    """Metadata for one deduplicated physical sign accepted into the SPRT posterior."""

    text: str
    sign_type: str  # "ROOM" or "EXPLICIT"
    odom_xy: Optional[Tuple[float, float]] = None
    odom_z: Optional[float] = None
    z_height_m: Optional[float] = None
    transit_only: bool = False
    observations: int = 1
    first_timestamp: Optional[float] = None
    last_timestamp: Optional[float] = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "text": self.text,
            "sign_type": self.sign_type,
            "odom_xy": list(self.odom_xy) if self.odom_xy is not None else None,
            "odom_z": self.odom_z,
            "z_height_m": self.z_height_m,
            "transit_only": self.transit_only,
            "observations": self.observations,
        }


class SPRTFloorReasoner:
    """Sequential Bayesian / SPRT multi-grammar floor inference & deferred binding engine."""

    def __init__(
        self,
        f_prev: Optional[int] = None,
        elevator_dir: Optional[str] = None,
        prev_floor_texts: Optional[Sequence[str]] = None,
        ride_duration_s: Optional[float] = None,
        cross_floor_history: Optional[Dict[int, Sequence[str]]] = None,
        min_floor: int = -2,
        max_floor: int = 35,
        include_zero_floor: bool = False,
        max_room: int = 40,
        lock_posterior_thresh: float = 0.90,
        min_independent_signs: int = 2,
        min_sign_displacement_m: float = 0.45,
        max_same_floor_dz_m: float = 2.2,
        epsilon_outlier: float = 0.08,
        uniform_vocab_size: float = 450.0,
        wrong_dir_residual: float = 0.01,
        max_ride_floor_delta: int = 12,
        room_grammars: Optional[Sequence[GrammarPlugin]] = None,
        explicit_grammar: Optional[ExplicitFloorGrammar] = None,
        F_prev: Optional[int] = None,
    ) -> None:
        if f_prev is None and F_prev is not None:
            f_prev = F_prev
        self.floors: List[int] = [
            f
            for f in range(min_floor, max_floor + 1)
            if include_zero_floor or f != 0
        ]
        self._floor_to_idx: Dict[int, int] = {f: i for i, f in enumerate(self.floors)}
        self.max_room = max_room
        self._suffix_cache = _RoomSuffixCache(max_room=max_room)

        if room_grammars is None or explicit_grammar is None:
            default_rooms, default_exp = build_default_grammars(
                max_room=max_room, ff_max_floor=max(10, max_floor)
            )
            self.room_grammars: List[GrammarPlugin] = (
                list(room_grammars) if room_grammars is not None else default_rooms
            )
            self.explicit_grammar: ExplicitFloorGrammar = (
                explicit_grammar if explicit_grammar is not None else default_exp
            )
        else:
            self.room_grammars = list(room_grammars)
            self.explicit_grammar = explicit_grammar

        self.lock_posterior_thresh = float(lock_posterior_thresh)
        self.min_independent_signs = int(min_independent_signs)
        self.min_sign_displacement_m = float(min_sign_displacement_m)
        self.max_same_floor_dz_m = float(max_same_floor_dz_m)
        self.epsilon_outlier = float(epsilon_outlier)
        self.uniform_base = 1.0 / float(uniform_vocab_size)
        self.wrong_dir_residual = float(wrong_dir_residual)
        self.max_ride_floor_delta = int(max_ride_floor_delta)

        # Joint posterior matrix shape: (num_floors, num_room_grammars)
        self.joint_posterior = np.ones(
            (len(self.floors), len(self.room_grammars)), dtype=np.float64
        )
        self._signs_by_text: Dict[str, SignRecord] = {}
        self._accepted_order: List[str] = []
        self._Explicit_seen_only: bool = False
        self.state: str = "PENDING"
        self.locked_floor: Optional[int] = None
        self.epoch: int = 0
        self.conflict_veto: bool = False
        self.conflict_details: List[str] = []
        self.is_in_stair_transit: bool = False
        self.transit_hints: List[Dict[str, Any]] = []

        self.reset(
            f_prev=f_prev,
            elevator_dir=elevator_dir,
            prev_floor_texts=prev_floor_texts,
            ride_duration_s=ride_duration_s,
            cross_floor_history=cross_floor_history,
        )

    def _floor_steps(self, f_target: int, f_origin: int) -> int:
        """Signed discrete floor count between two floors (skipping 0 when absent)."""
        if f_target not in self._floor_to_idx or f_origin not in self._floor_to_idx:
            return f_target - f_origin
        return self._floor_to_idx[f_target] - self._floor_to_idx[f_origin]

    def _build_floor_prior(
        self,
        f_prev: Optional[int],
        elevator_dir: Optional[str],
        ride_duration_s: Optional[float],
    ) -> np.ndarray:
        n_f = len(self.floors)
        if f_prev is None or f_prev not in self._floor_to_idx:
            prior = np.ones(n_f, dtype=np.float64) / float(n_f)
            return prior

        dir_norm = elevator_dir.strip().upper() if elevator_dir else None
        deltas = np.array([self._floor_steps(f, f_prev) for f in self.floors], dtype=np.float64)

        if dir_norm in ("UP", "DOWN"):
            forward_mask = (deltas > 0) if dir_norm == "UP" else (deltas < 0)
            backward_mask = ~forward_mask
            abs_d = np.abs(deltas)

            fwd_weights = np.zeros(n_f, dtype=np.float64)
            in_horizon = forward_mask & (abs_d <= self.max_ride_floor_delta)
            beyond_horizon = forward_mask & (abs_d > self.max_ride_floor_delta)

            if ride_duration_s is not None and ride_duration_s > 0.0:
                est_steps = float(np.clip((ride_duration_s - 2.0) / 3.0, 1.0, self.max_ride_floor_delta))
                fwd_weights[in_horizon] = np.exp(
                    -0.5 * ((abs_d[in_horizon] - est_steps) / 2.4) ** 2
                )
            else:
                # Monotone decayed ride-duration prior over 1 <= |Delta F| <= 12
                fwd_weights[in_horizon] = np.exp(-(abs_d[in_horizon] - 1.0) / 3.2)

            fwd_weights[beyond_horizon] = 0.002 * np.exp(
                -(abs_d[beyond_horizon] - self.max_ride_floor_delta) / 4.0
            )

            fwd_sum = float(fwd_weights.sum())
            if fwd_sum <= 0.0:
                return np.ones(n_f, dtype=np.float64) / float(n_f)

            # Wrong-direction / same-floor residual mass = wrong_dir_residual (default 0.01)
            bwd_weights = np.zeros(n_f, dtype=np.float64)
            same_mask = deltas == 0
            strict_bwd_mask = backward_mask & (~same_mask)
            if np.any(same_mask) and np.any(strict_bwd_mask):
                bwd_weights[same_mask] = 0.7 * self.wrong_dir_residual
                bwd_weights[strict_bwd_mask] = (0.3 * self.wrong_dir_residual) / float(
                    np.sum(strict_bwd_mask)
                )
            elif np.any(backward_mask):
                bwd_weights[backward_mask] = self.wrong_dir_residual / float(np.sum(backward_mask))

            bwd_mass = float(bwd_weights.sum())
            prior = bwd_weights + (1.0 - bwd_mass) * (fwd_weights / fwd_sum)
            return prior / float(prior.sum())

        # f_prev known, direction unknown: symmetric decay around f_prev
        abs_d = np.abs(deltas)
        weights = np.where(
            abs_d == 0,
            0.05,
            np.where(
                abs_d <= self.max_ride_floor_delta,
                np.exp(-(abs_d - 1.0) / 3.5),
                0.002,
            ),
        )
        return weights / float(weights.sum())

    def _build_grammar_prior(
        self,
        f_prev: Optional[int],
        prev_floor_texts: Optional[Sequence[str]],
        cross_floor_history: Optional[Dict[int, Sequence[str]]],
    ) -> np.ndarray:
        g_prior = np.array([max(1e-6, g.prior_weight) for g in self.room_grammars], dtype=np.float64)
        g_prior /= float(g_prior.sum())

        history: List[Tuple[Optional[int], str]] = []
        if cross_floor_history:
            for flr, texts in cross_floor_history.items():
                for t in texts:
                    nt = normalize_sign_text(t)
                    if nt:
                        history.append((flr, nt))
        if prev_floor_texts:
            for t in prev_floor_texts:
                nt = normalize_sign_text(t)
                if nt:
                    history.append((f_prev, nt))

        if not history:
            return g_prior

        # Bayesian update of building grammar G given previously observed floor texts
        eps = self.epsilon_outlier
        u_val = self.uniform_base
        for hist_floor, nt in history:
            # Skip pure explicit signs when updating room-number grammar prior
            if self.explicit_grammar.exact_parse_floor(nt) is not None:
                continue
            g_like = np.zeros(len(self.room_grammars), dtype=np.float64)
            for j, g in enumerate(self.room_grammars):
                if hist_floor is not None:
                    l_conf = g.confusion_likelihood(nt, hist_floor, self._suffix_cache)
                else:
                    # Marginalize uniformly over floors if floor index of previous sample was unknown
                    l_conf = float(
                        np.mean([g.confusion_likelihood(nt, fl, self._suffix_cache) for fl in self.floors])
                    )
                g_like[j] = (1.0 - eps) * l_conf + eps * u_val
            g_prior *= g_like
            s = float(g_prior.sum())
            if s > 0.0:
                g_prior /= s
            else:
                g_prior = np.ones(len(self.room_grammars), dtype=np.float64) / float(
                    len(self.room_grammars)
                )

        return g_prior

    def reset(
        self,
        f_prev: Optional[int] = None,
        elevator_dir: Optional[str] = None,
        prev_floor_texts: Optional[Sequence[str]] = None,
        ride_duration_s: Optional[float] = None,
        cross_floor_history: Optional[Dict[int, Sequence[str]]] = None,
        F_prev: Optional[int] = None,
    ) -> Dict[str, Any]:
        """Reset posterior for a newly entered floor using elevator & cross-floor priors."""
        if f_prev is None and F_prev is not None:
            f_prev = F_prev
        self.f_prev = f_prev
        self.elevator_dir = elevator_dir.strip().upper() if elevator_dir else None
        self.ride_duration_s = ride_duration_s

        f_prior = self._build_floor_prior(f_prev, self.elevator_dir, ride_duration_s)
        g_prior = self._build_grammar_prior(f_prev, prev_floor_texts, cross_floor_history)
        self.joint_posterior = np.outer(f_prior, g_prior)
        self.joint_posterior /= float(self.joint_posterior.sum())

        self._signs_by_text.clear()
        self._accepted_order.clear()
        self.state = "PENDING"
        self.locked_floor = None
        self.epoch += 1
        self.conflict_veto = False
        self.conflict_details = []
        self.is_in_stair_transit = False
        self.transit_hints = []
        return self.get_status()

    def notify_odom_z(
        self, odom_z: float, is_in_stair_transit: bool = False
    ) -> Optional[Dict[str, Any]]:
        """Update stair-transit status and reset stale cross-floor signs when |ΔZ| > max_same_floor_dz_m."""
        z_cur = float(odom_z)
        self.is_in_stair_transit = bool(is_in_stair_transit)
        stale_recs = [
            rec
            for rec in self._signs_by_text.values()
            if rec.odom_z is not None and abs(z_cur - rec.odom_z) > self.max_same_floor_dz_m
        ]
        if stale_recs:
            ref_z = stale_recs[0].odom_z if stale_recs[0].odom_z is not None else z_cur
            dz_m = z_cur - ref_z
            cleared = list(self._accepted_order)
            prev_locked = self.locked_floor
            climb_dir = "UP" if dz_m > 0.0 else "DOWN"
            self.reset(
                f_prev=prev_locked,
                elevator_dir=climb_dir if prev_locked is not None else None,
            )
            self.is_in_stair_transit = bool(is_in_stair_transit)
            if self.is_in_stair_transit:
                self.state = "PENDING_TRANSIT"
            return {
                "event": "STAIRS_Z_RESET",
                "epoch": self.epoch,
                "prev_z_m": round(float(ref_z), 3),
                "new_z_m": round(z_cur, 3),
                "dz_m": round(float(dz_m), 3),
                "dir": climb_dir,
                "prev_locked_floor": prev_locked,
                "cleared_signs": cleared,
            }

        if not self.is_in_stair_transit and self.state == "PENDING_TRANSIT":
            self.state = "PENDING"
            self._check_lock_gate()
        elif self.is_in_stair_transit and self.state == "PENDING":
            self.state = "PENDING_TRANSIT"
        return None

    def _detect_conflicts(self) -> Tuple[bool, List[str]]:
        """Detect hard floor contradictions among currently pooled signs.

        Rules:
          1. Two EXPLICIT signs parsing to different floors -> conflict veto.
          2. An EXPLICIT floor sign vs a ROOM sign where NO valid room grammar maps the
             room text to the explicit floor, while at least one room grammar maps it
             to a different floor -> conflict veto (prevents Bag-2 `3F + 405 -> LOCKED 3F`).
        """
        records = [self._signs_by_text[k] for k in self._accepted_order]
        exp_floors: List[Tuple[str, int]] = []
        room_texts: List[str] = []
        for rec in records:
            if rec.sign_type == "EXPLICIT":
                fe = self.explicit_grammar.exact_parse_floor(rec.text)
                if fe is not None:
                    exp_floors.append((rec.text, fe))
            else:
                room_texts.append(rec.text)

        conflicts: List[str] = []
        # Rule 1: conflicting explicit floor tags
        if len(exp_floors) >= 2:
            for i in range(len(exp_floors)):
                for j in range(i + 1, len(exp_floors)):
                    if exp_floors[i][1] != exp_floors[j][1]:
                        conflicts.append(
                            f"{exp_floors[i][0]}({exp_floors[i][1]}F)!={exp_floors[j][0]}({exp_floors[j][1]}F)"
                        )

        # Rule 2: explicit floor vs room candidate grammar parse
        for exp_txt, f_exp in exp_floors:
            for r_txt in room_texts:
                parsed_floors: List[Tuple[str, int]] = []
                for g in self.room_grammars:
                    fg = g.exact_parse_floor(r_txt)
                    if fg is not None:
                        parsed_floors.append((g.name, fg))
                if not parsed_floors:
                    continue
                if any(fg == f_exp for _, fg in parsed_floors):
                    continue
                other_desc = "/".join(f"{gn}:{fg}F" for gn, fg in parsed_floors[:2])
                conflicts.append(f"{exp_txt}({f_exp}F)!={r_txt}({other_desc})")

        return (len(conflicts) > 0), conflicts

    def _classify_sign_type(self, norm_obs: str) -> str:
        if self.explicit_grammar.exact_parse_floor(norm_obs) is not None:
            return "EXPLICIT"
        # Check if much closer to an explicit sign than any 3/4-digit room number
        if len(norm_obs) <= 3 and any(ch in norm_obs for ch in ("F", "L", "G")) and not norm_obs.isdigit():
            return "EXPLICIT"
        if re.fullmatch(r"B[1-5]", norm_obs):
            return "EXPLICIT"
        return "ROOM"

    def _compute_likelihood_matrix(self, norm_obs: str, sign_type: str) -> np.ndarray:
        """Evaluate P(norm_obs | F, G) = (1 - eps) * L_confusion(norm_obs | F, G) + eps * U."""
        n_f = len(self.floors)
        n_g = len(self.room_grammars)
        eps = self.epsilon_outlier
        u_val = self.uniform_base

        if sign_type == "EXPLICIT":
            # Explicit plaque informs F across all latent room grammars G
            exp_col = np.array(
                [
                    self.explicit_grammar.confusion_likelihood(norm_obs, fl, self._suffix_cache)
                    for fl in self.floors
                ],
                dtype=np.float64,
            )
            # Scale by 1/max_room so likelihood ratio magnitude matches room-catalog scale cleanly,
            # or use generative explicit catalog size (1 plaque convention per floor, stronger LR)
            # Capped by outlier mixture eps * u_val for robustness against corrupted plaques.
            like_col = (1.0 - eps) * (0.25 * exp_col) + eps * u_val
            return np.repeat(like_col[:, None], n_g, axis=1)

        l_mat = np.zeros((n_f, n_g), dtype=np.float64)
        for i, fl in enumerate(self.floors):
            exp_l = 0.08 * self.explicit_grammar.confusion_likelihood(norm_obs, fl, self._suffix_cache)
            for j, g in enumerate(self.room_grammars):
                room_l = g.confusion_likelihood(norm_obs, fl, self._suffix_cache)
                l_mat[i, j] = (1.0 - eps) * max(room_l, exp_l) + eps * u_val
        return l_mat

    def update(
        self,
        raw_text: str,
        odom_xy: Optional[Sequence[float]] = None,
        odom_z: Optional[float] = None,
        z_height_m: Optional[float] = None,
        timestamp: Optional[float] = None,
        is_in_stair_transit: bool = False,
    ) -> Dict[str, Any]:
        """Process a single candidate sign text observation with spatial+lexical deduplication."""
        if odom_z is not None:
            self.notify_odom_z(float(odom_z), is_in_stair_transit=is_in_stair_transit)
        else:
            self.is_in_stair_transit = bool(is_in_stair_transit)
            if self.is_in_stair_transit and self.state == "PENDING":
                self.state = "PENDING_TRANSIT"
            elif not self.is_in_stair_transit and self.state == "PENDING_TRANSIT":
                self.state = "PENDING"

        norm_obs = normalize_sign_text(raw_text)
        if not norm_obs:
            return self.get_status()

        xy_tuple: Optional[Tuple[float, float]] = None
        if odom_xy is not None and len(odom_xy) >= 2:
            xy_tuple = (float(odom_xy[0]), float(odom_xy[1]))
        z_val = float(odom_z) if odom_z is not None else None

        # 1. Lexical deduplication: repeated observation of an already-accepted sign updates metadata once
        if norm_obs in self._signs_by_text:
            rec = self._signs_by_text[norm_obs]
            rec.observations += 1
            if xy_tuple is not None:
                rec.odom_xy = xy_tuple
            if z_val is not None:
                rec.odom_z = z_val
            if z_height_m is not None:
                rec.z_height_m = float(z_height_m)
            if timestamp is not None:
                rec.last_timestamp = float(timestamp)
            return self.get_status()

        # 2. Odometry displacement gate: distinct physical signs require dist >= min_sign_displacement_m
        if xy_tuple is not None and self.min_sign_displacement_m > 0.0:
            for existing_rec in self._signs_by_text.values():
                if existing_rec.odom_xy is not None:
                    dx = xy_tuple[0] - existing_rec.odom_xy[0]
                    dy = xy_tuple[1] - existing_rec.odom_xy[1]
                    dist = math.hypot(dx, dy)
                    if dist < self.min_sign_displacement_m:
                        # Defer acceptance until robot advances >= min_sign_displacement_m
                        return self.get_status()

        # 3. Accept new independent physical sign & perform Bayesian posterior update
        sign_type = self._classify_sign_type(norm_obs)
        rec = SignRecord(
            text=norm_obs,
            sign_type=sign_type,
            odom_xy=xy_tuple,
            odom_z=z_val,
            z_height_m=float(z_height_m) if z_height_m is not None else None,
            transit_only=bool(self.is_in_stair_transit),
            observations=1,
            first_timestamp=float(timestamp) if timestamp is not None else None,
            last_timestamp=float(timestamp) if timestamp is not None else None,
        )
        self._signs_by_text[norm_obs] = rec
        self._accepted_order.append(norm_obs)
        if self.is_in_stair_transit:
            self.transit_hints.append(
                {
                    "text": norm_obs,
                    "sign_type": sign_type,
                    "odom_z": z_val,
                    "timestamp": float(timestamp) if timestamp is not None else None,
                }
            )

        like_mat = self._compute_likelihood_matrix(norm_obs, sign_type)
        self.joint_posterior *= like_mat
        total_mass = float(self.joint_posterior.sum())
        if total_mass > 0.0 and math.isfinite(total_mass):
            self.joint_posterior /= total_mass
        else:
            self.joint_posterior.fill(1.0 / float(self.joint_posterior.size))

        # 4. Check conflict veto & SPRT deferred binding gate
        self._check_lock_gate()
        return self.get_status()

    def update_from_spotted_signs(
        self,
        spotted_signs: Iterable[Any],
        odom_xy: Optional[Sequence[float]] = None,
        odom_z: Optional[float] = None,
        timestamp: Optional[float] = None,
        is_in_stair_transit: bool = False,
    ) -> Dict[str, Any]:
        """Batch-update from VisualSignSpotter outputs (skipping rejected distractors)."""
        if odom_z is not None:
            self.notify_odom_z(float(odom_z), is_in_stair_transit=is_in_stair_transit)
        for item in spotted_signs:
            if hasattr(item, "accepted") and not item.accepted:
                continue
            text = getattr(item, "normalized_text", None) or getattr(item, "raw_text", "")
            z_h = getattr(item, "estimated_z_m", None)
            self.update(
                raw_text=text,
                odom_xy=odom_xy,
                odom_z=odom_z,
                z_height_m=z_h,
                timestamp=timestamp,
                is_in_stair_transit=is_in_stair_transit,
            )
        return self.get_status()

    def _check_lock_gate(self) -> None:
        if self.state == "LOCKED":
            return
        has_conflict, conflicts = self._detect_conflicts()
        self.conflict_veto = has_conflict
        self.conflict_details = conflicts
        if self.is_in_stair_transit:
            self.state = "PENDING_TRANSIT"
            return
        if has_conflict:
            self.state = "PENDING"
            return

        floor_post = self.joint_posterior.sum(axis=1)
        best_idx = int(np.argmax(floor_post))
        max_p = float(floor_post[best_idx])

        n_total = len(self._signs_by_text)
        n_room = sum(1 for r in self._signs_by_text.values() if r.sign_type == "ROOM")
        n_exp = sum(1 for r in self._signs_by_text.values() if r.sign_type == "EXPLICIT")

        # Gate: max_f P(F=f) >= 0.90 AND num_independent_signs >= 2
        # (covers >=2 room signs, >=1 explicit + >=1 room sign, or >=2 explicit signs)
        enough_signs = (n_total >= self.min_independent_signs) or (
            n_exp >= 1 and n_room >= 1 and self.min_independent_signs <= 2
        )
        if max_p >= self.lock_posterior_thresh and enough_signs:
            self.state = "LOCKED"
            self.locked_floor = self.floors[best_idx]

    def get_floor_posterior(self) -> Dict[int, float]:
        floor_post = self.joint_posterior.sum(axis=1)
        return {fl: float(floor_post[i]) for i, fl in enumerate(self.floors)}

    def get_grammar_posterior(self) -> Dict[str, float]:
        gram_post = self.joint_posterior.sum(axis=0)
        return {g.name: float(gram_post[j]) for j, g in enumerate(self.room_grammars)}

    def get_status(self) -> Dict[str, Any]:
        """Return structured posterior & binding status dictionary for RViz2 HUD and ROS 2 manager."""
        floor_post = self.joint_posterior.sum(axis=1)
        gram_post = self.joint_posterior.sum(axis=0)

        top_f_indices = np.argsort(floor_post)[::-1][:3]
        posterior_top3: List[Tuple[int, float]] = [
            (self.floors[int(i)], round(float(floor_post[int(i)]), 6)) for i in top_f_indices
        ]

        top_g_indices = np.argsort(gram_post)[::-1][:3]
        grammar_top3: List[Tuple[str, float]] = [
            (self.room_grammars[int(j)].name, round(float(gram_post[int(j)]), 6))
            for j in top_g_indices
        ]

        records = [self._signs_by_text[k] for k in self._accepted_order]
        n_room = sum(1 for r in records if r.sign_type == "ROOM")
        n_exp = sum(1 for r in records if r.sign_type == "EXPLICIT")

        if n_exp > 0 and n_room == 0:
            inferred_grammar = self.explicit_grammar.name
        else:
            inferred_grammar = grammar_top3[0][0]

        return {
            "state": self.state,
            "epoch": self.epoch,
            "locked_floor": self.locked_floor,
            "best_floor_estimate": posterior_top3[0][0],
            "max_posterior": posterior_top3[0][1],
            "posterior_top3": posterior_top3,
            "floor_posterior": {fl: float(floor_post[i]) for i, fl in enumerate(self.floors)},
            "inferred_grammar": inferred_grammar,
            "grammar_posterior_top3": grammar_top3,
            "independent_signs": [r.to_dict() for r in records],
            "independent_sign_texts": [r.text for r in records],
            "num_independent_signs": len(records),
            "num_room_signs": n_room,
            "num_explicit_signs": n_exp,
            "conflict_veto": self.conflict_veto,
            "conflict_details": list(self.conflict_details),
            "is_in_stair_transit": self.is_in_stair_transit,
            "transit_hints": list(self.transit_hints),
        }
