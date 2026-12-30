"""Reusable L2 Sliding-Door Kinematic Detector & L3 On-Demand Elevator Sticker Classifier.

Empirically validated on 18 real-bag L1 candidate windows across indoor/stairs/outdoor
Odin1 MCAP captures (results/elevator_l2l3_probe_20261229):
  - L1 360-deg box/ceiling fails (0/7) on forward-facing narrow-cone dToF sensors.
  - L2_enter (stationary robot, localized 15-120 deg sector range drop >= 1.5 m from
    >= 3.5 m open to <= 2.5 m closed while >= 60% non-door walls hold within <= 0.45 m
    and robot_dxy < 0.8 m): 100.0% Precision, 85.7% Recall (6/6 door-facing rides, 0/11 FPs).
  - L3_sticker (on-demand single-shot RapidOCR reusing existing engine, 0% continuous idle
    cost): 100.0% Precision, 85.7% Recall (6/6 door-facing rides, 0/11 FPs).

Intended to be OR'd with the IMU stillness gate (`MonotonicElevatorTracker`) so side-wall
facing rides (e.g. `145004_w08`) remain covered once IMU chassis vibration is damped.
"""

from __future__ import annotations

from collections import deque
from typing import Any, Deque, Dict, List, Optional, Sequence, Tuple

import numpy as np

DEFAULT_STRICT_STICKER_KEYWORDS: Tuple[str, ...] = (
    "请勿靠门",
    "请勿推门",
    "小孩乘梯",
    "请勿扒门",
    "严禁倚靠",
    "小心夹手",
    "禁止扒门",
    "请勿倚门",
    "靠门",
)


def quat_xyzw_to_rot(q: Sequence[float]) -> np.ndarray:
    """Convert quaternion (qx, qy, qz, qw) to 3x3 rotation matrix."""
    qx, qy, qz, qw = [float(v) for v in q]
    n = float(np.sqrt(qx * qx + qy * qy + qz * qz + qw * qw))
    if n < 1e-9:
        return np.eye(3, dtype=np.float64)
    qx, qy, qz, qw = qx / n, qy / n, qz / n, qw / n
    return np.array(
        [
            [1.0 - 2.0 * (qy * qy + qz * qz), 2.0 * (qx * qy - qz * qw), 2.0 * (qx * qz + qy * qw)],
            [2.0 * (qx * qy + qz * qw), 1.0 - 2.0 * (qx * qx + qz * qz), 2.0 * (qy * qz - qx * qw)],
            [2.0 * (qx * qz - qy * qw), 2.0 * (qy * qz + qx * qw), 1.0 - 2.0 * (qx * qx + qy * qy)],
        ],
        dtype=np.float64,
    )


def polar_profile_72(
    xyz_world_rel: np.ndarray,
    z_lo: float = -0.20,
    z_hi: float = 1.40,
    min_range_m: float = 0.25,
    min_pts_per_bin: int = 3,
) -> np.ndarray:
    """Compute 72-bin (5 deg) horizontal median range profile in yaw/gravity-aligned frame."""
    prof = np.full(72, np.nan, dtype=np.float64)
    if xyz_world_rel is None or xyz_world_rel.shape[0] < 20:
        return prof
    pts = np.asarray(xyz_world_rel, dtype=np.float64)
    mask = (pts[:, 2] >= z_lo) & (pts[:, 2] <= z_hi)
    xy = pts[mask, :2]
    if xy.shape[0] < 20:
        return prof
    r = np.hypot(xy[:, 0], xy[:, 1])
    valid = np.isfinite(r) & (r > min_range_m)
    xy = xy[valid]
    r = r[valid]
    if r.size < 20:
        return prof
    ang = np.degrees(np.arctan2(xy[:, 1], xy[:, 0]))
    bins = np.clip(np.floor((ang + 180.0) / 5.0).astype(np.int32), 0, 71)
    for b in range(72):
        rb = r[bins == b]
        if rb.size >= min_pts_per_bin:
            prof[b] = float(np.median(rb))
    return prof


def _nanmedian_stack(profiles: List[np.ndarray]) -> np.ndarray:
    if not profiles:
        return np.full(72, np.nan, dtype=np.float64)
    mat = np.vstack(profiles)
    out = np.full(72, np.nan, dtype=np.float64)
    for b in range(72):
        col = mat[:, b]
        fin = col[np.isfinite(col)]
        if fin.size > 0:
            out[b] = float(np.median(fin))
    return out


class SlidingDoorEnterDetector:
    """L2_enter: detect elevator sliding door closing while robot remains nearly stationary.

    Maintains a bounded ring buffer of ~`history_s` yaw-aligned 72-bin polar range profiles.
    Fires when a localized 15..120 deg aperture drops >= `drop_thresh_m` (open >= `r_open_min_m`
    -> closed <= `r_closed_max_m`) while >= `static_min_frac` of non-door wall sectors remain
    within median |delta_r| <= `static_stab_max_m` AND robot XY displacement < `max_robot_dxy_m`.
    """

    def __init__(
        self,
        drop_thresh_m: float = 1.5,
        r_open_min_m: float = 3.5,
        r_closed_max_m: float = 2.5,
        static_stab_max_m: float = 0.45,
        static_min_frac: float = 0.60,
        max_robot_dxy_m: float = 0.80,
        min_width_deg: int = 15,
        max_width_deg: int = 120,
        history_s: float = 8.0,
        z_lo: float = -0.20,
        z_hi: float = 1.40,
    ) -> None:
        self.drop_thresh_m = float(drop_thresh_m)
        self.r_open_min_m = float(r_open_min_m)
        self.r_closed_max_m = float(r_closed_max_m)
        self.static_stab_max_m = float(static_stab_max_m)
        self.static_min_frac = float(static_min_frac)
        self.max_robot_dxy_m = float(max_robot_dxy_m)
        self.min_width_bins = max(1, int(round(min_width_deg / 5.0)))
        self.max_width_bins = min(36, int(round(max_width_deg / 5.0)))
        self.history_s = float(history_s)
        self.z_lo = float(z_lo)
        self.z_hi = float(z_hi)
        self._ring: Deque[Tuple[float, np.ndarray, Tuple[float, float]]] = deque()

    def clear(self) -> None:
        self._ring.clear()

    def update_scan(
        self,
        stamp_s: float,
        xyz_world_rel: np.ndarray,
        odom_xy: Tuple[float, float],
    ) -> None:
        """Append one yaw/gravity-aligned LiDAR scan to the sliding ring buffer."""
        ts = float(stamp_s)
        prof = polar_profile_72(xyz_world_rel, z_lo=self.z_lo, z_hi=self.z_hi)
        if int(np.sum(np.isfinite(prof))) < 6:
            return
        self._ring.append((ts, prof, (float(odom_xy[0]), float(odom_xy[1]))))
        cutoff = ts - self.history_s
        while self._ring and self._ring[0][0] < cutoff:
            self._ring.popleft()

    def evaluate_enter(
        self,
        t_now_s: float,
        t_open_anchor_s: Optional[float] = None,
    ) -> Dict[str, Any]:
        """Evaluate whether a localized sliding door closed cleanly ahead of the stationary robot."""
        if len(self._ring) < 2:
            return {"triggered": False, "reason": "insufficient_history"}

        now = float(t_now_s)
        if t_open_anchor_s is not None:
            ta = float(t_open_anchor_s)
            open_samples = [it for it in self._ring if (ta - 4.0) <= it[0] <= (ta - 0.3)]
            closed_samples = [it for it in self._ring if (now - 1.8) <= it[0] <= now]
            # Fallback to slightly wider open slice if cabin entry started early
            if not open_samples:
                open_samples = [it for it in self._ring if it[0] <= (ta + 0.3)]
        else:
            # Generic 4.5s ring-buffer split (oldest window vs newest window)
            open_samples = [it for it in self._ring if (now - 5.0) <= it[0] <= (now - 2.0)]
            closed_samples = [it for it in self._ring if (now - 1.5) <= it[0] <= now]

        if not open_samples or not closed_samples:
            return {
                "triggered": False,
                "reason": "missing_open_or_closed_window",
                "n_open": len(open_samples),
                "n_closed": len(closed_samples),
            }

        # Check robot XY displacement between open and closed median positions
        open_xy = np.median(np.array([it[2] for it in open_samples], dtype=np.float64), axis=0)
        closed_xy = np.median(np.array([it[2] for it in closed_samples], dtype=np.float64), axis=0)
        robot_dxy_m = float(np.hypot(closed_xy[0] - open_xy[0], closed_xy[1] - open_xy[1]))
        if robot_dxy_m >= self.max_robot_dxy_m:
            return {
                "triggered": False,
                "reason": "robot_moved",
                "robot_dxy_m": round(robot_dxy_m, 3),
                "n_open": len(open_samples),
                "n_closed": len(closed_samples),
            }

        r_open = _nanmedian_stack([it[1] for it in open_samples])
        r_closed = _nanmedian_stack([it[1] for it in closed_samples])
        both = np.isfinite(r_open) & np.isfinite(r_closed)
        n_both = int(np.sum(both))
        if n_both < 12:
            return {
                "triggered": False,
                "reason": "insufficient_overlap_bins",
                "n_both_bins": n_both,
                "robot_dxy_m": round(robot_dxy_m, 3),
            }

        diff = r_open - r_closed
        diff2 = np.concatenate([diff, diff])
        ro2 = np.concatenate([r_open, r_open])
        rc2 = np.concatenate([r_closed, r_closed])
        both2 = np.concatenate([both, both])

        best: Optional[Dict[str, Any]] = None
        for w in range(self.min_width_bins, self.max_width_bins + 1):
            for s in range(72):
                m = both2[s : s + w]
                if int(np.sum(m)) < max(2, int(round(0.6 * w))):
                    continue
                d_med = float(np.median(diff2[s : s + w][m]))
                ro_med = float(np.median(ro2[s : s + w][m]))
                rc_med = float(np.median(rc2[s : s + w][m]))
                if d_med < self.drop_thresh_m:
                    continue
                if ro_med < self.r_open_min_m or rc_med > self.r_closed_max_m:
                    continue
                # Non-door static wall stability check
                non_door = np.ones(72, dtype=bool)
                for k in range(w):
                    non_door[(s + k) % 72] = False
                stab_mask = both & non_door
                stab_n = int(np.sum(stab_mask))
                stab_frac = float(stab_n) / float(n_both)
                if stab_n < 6 or stab_frac < self.static_min_frac:
                    continue
                stab_m = float(np.median(np.abs(diff[stab_mask])))
                if stab_m > self.static_stab_max_m:
                    continue
                if best is None or d_med > best["delta_r_m"]:
                    best = {
                        "triggered": True,
                        "reason": "door_close_confirmed",
                        "delta_r_m": round(d_med, 3),
                        "r_open_m": round(ro_med, 3),
                        "r_closed_m": round(rc_med, 3),
                        "width_deg": int(w * 5),
                        "angle_deg": round((s + 0.5 * w) * 5.0 - 180.0, 1),
                        "static_stab_m": round(stab_m, 3),
                        "static_wall_frac": round(stab_frac, 3),
                        "robot_dxy_m": round(robot_dxy_m, 3),
                        "n_both_bins": n_both,
                    }

        if best is not None:
            return best
        return {
            "triggered": False,
            "reason": "no_door_signature",
            "robot_dxy_m": round(robot_dxy_m, 3),
            "n_both_bins": n_both,
        }


class ElevatorStickerClassifier:
    """L3 on-demand strict elevator door safety-sticker lexicon classifier.

    Reuses the host's existing RapidOCR callable with 0% continuous idle cost;
    default lexicon intentionally omits noisy generic words (e.g. '层', '欢迎', 'HME', 'SPORT').
    """

    def __init__(
        self,
        ocr_engine: Any = None,
        extra_keywords: Sequence[str] = (),
        keywords: Optional[Sequence[str]] = None,
    ) -> None:
        self._ocr_engine = ocr_engine
        base = tuple(keywords) if keywords is not None else DEFAULT_STRICT_STICKER_KEYWORDS
        extras = tuple(str(k).strip() for k in extra_keywords if str(k).strip())
        self.keywords: Tuple[str, ...] = base + extras

    def classify_texts(self, texts: Sequence[str]) -> Dict[str, Any]:
        matched_texts: List[str] = []
        matched_keywords: List[str] = []
        cleaned = [str(t).strip() for t in texts if str(t).strip()]
        for txt in cleaned:
            txt_u = txt.upper()
            for kw in self.keywords:
                if kw in txt or kw.upper() in txt_u:
                    matched_texts.append(txt)
                    if kw not in matched_keywords:
                        matched_keywords.append(kw)
                    break
        return {
            "matched": len(matched_texts) > 0,
            "matched_texts": matched_texts,
            "matched_keywords": matched_keywords,
            "raw_texts": cleaned,
        }

    def classify_image(self, image_bgr: np.ndarray) -> Dict[str, Any]:
        import time

        if self._ocr_engine is None:
            return {
                "matched": False,
                "matched_texts": [],
                "matched_keywords": [],
                "raw_texts": [],
                "inference_ms": 0.0,
                "error": "no_ocr_engine",
            }
        t0 = time.perf_counter()
        raw_out = self._ocr_engine(image_bgr)
        ms = (time.perf_counter() - t0) * 1000.0
        # Handle both rapidocr_onnxruntime -> (list, elapse) and rapidocr -> object with txts
        items = raw_out[0] if isinstance(raw_out, tuple) else raw_out
        texts: List[str] = []
        if items:
            if hasattr(items, "txts") and items.txts is not None:
                texts = [str(t) for t in items.txts]
            else:
                for entry in items:
                    if isinstance(entry, (list, tuple)) and len(entry) >= 2:
                        texts.append(str(entry[1]))
        out = self.classify_texts(texts)
        out["inference_ms"] = round(ms, 2)
        return out
