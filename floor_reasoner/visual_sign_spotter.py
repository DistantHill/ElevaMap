"""Zero-Training RapidOCR Visual Sign Spotter with Motion-Blur & 3D Mounting-Height Gates.

Pipeline per frame:
  1. Motion-blur gate:
     - Rejects frames when robot angular speed |omega| >= max_angular_vel_rad_s (0.35 rad/s).
     - Rejects blurred/featureless frames via hybrid full-frame + tile-peak Laplacian variance.
  2. RapidOCR inference:
     - Supports both `rapidocr_onnxruntime.RapidOCR` and `rapidocr.RapidOCR` outputs.
  3. Multi-box semantic & spatial-context distractor rejection:
     - Filters non-room strings (`全场199元`, `限高2.2m`, `消防119`, `配电箱308`), including
       split multi-box plaques where a numeric box sits adjacent to a distractor keyword box.
  4. Projective 3D physical mounting-height gate:
     - Uses camera intrinsics (fx, fy, cx, cy), camera height z_cam, camera pitch, and
       optional depth/wall distance (defaulting to monocular apparent glyph-height scale)
       to estimate physical sign height z_sign in meters.
     - Rejects low boxes / floor markings / ceiling clutter outside [1.10, 2.35] m.
"""

from __future__ import annotations

import math
import re
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple, Union

import cv2
import numpy as np

from .sprt_floor_reasoner import ExplicitFloorGrammar, normalize_sign_text

_DISTRACTOR_KEYWORDS: Tuple[str, ...] = (
    "全场",
    "促销",
    "特价",
    "清仓",
    "立减",
    "折",
    "元",
    "￥",
    "¥",
    "限高",
    "限速",
    "限重",
    "消防",
    "火警",
    "消火栓",
    "灭火器",
    "配电",
    "电箱",
    "电压",
    "高压",
    "危险",
    "当心",
    "注意",
    "电话",
    "热线",
    "安全出口",
    "EXIT",
    "WC",
)

_REGEX_ROOM_CANDIDATE = re.compile(r"^(?:[0-9]{3,4}|[A-Z][0-9]{3})$")
_REGEX_DECIMAL_OR_UNIT = re.compile(r"\d+\.\d+\s*[A-Za-z%℃°]*|\d+\s*(?:元|米|KG|CM|MM|KM|V|KW|HZ)\b", re.IGNORECASE)


@dataclass
class CameraGeometry:
    """Pinhole camera intrinsics & mounting extrinsics relative to floor plane.

    Pitch sign convention matches ROS FLU base_link (+Y left axis):
      - camera_pitch_rad > 0 : camera optical axis pitched DOWNWARD toward floor
      - camera_pitch_rad = 0 : camera optical axis level with horizon
      - camera_pitch_rad < 0 : camera optical axis pitched UPWARD toward ceiling
    """

    fx: float
    fy: float
    cx: float
    cy: float
    camera_height_m: float = 0.43
    camera_pitch_rad: float = 0.0
    nominal_char_height_m: float = 0.095

    @classmethod
    def from_hfov(
        cls,
        width: int = 640,
        height: int = 480,
        hfov_deg: float = 78.0,
        camera_height_m: float = 0.43,
        camera_pitch_rad: float = 0.0,
        nominal_char_height_m: float = 0.095,
    ) -> "CameraGeometry":
        half_rad = 0.5 * math.radians(hfov_deg)
        fx = (0.5 * float(width)) / math.tan(half_rad)
        fy = fx
        return cls(
            fx=fx,
            fy=fy,
            cx=0.5 * float(width),
            cy=0.5 * float(height),
            camera_height_m=camera_height_m,
            camera_pitch_rad=camera_pitch_rad,
            nominal_char_height_m=nominal_char_height_m,
        )


@dataclass
class SpottedSign:
    """Structured OCR detection with 3D height estimate and acceptance/rejection verdict."""

    raw_text: str
    normalized_text: str
    ocr_score: float
    bbox: List[Tuple[float, float]]  # 4-corner polygon [(x0,y0), (x1,y1), (x2,y2), (x3,y3)]
    center_uv: Tuple[float, float]
    char_height_px: float
    estimated_depth_m: float
    estimated_z_m: float
    accepted: bool
    reject_reason: Optional[str] = None
    sign_category: str = "UNKNOWN"  # "ROOM", "EXPLICIT", or "DISTRACTOR"

    def to_dict(self) -> Dict[str, Any]:
        return {
            "raw_text": self.raw_text,
            "normalized_text": self.normalized_text,
            "ocr_score": round(self.ocr_score, 4),
            "bbox": [[round(x, 1), round(y, 1)] for x, y in self.bbox],
            "center_uv": [round(self.center_uv[0], 1), round(self.center_uv[1], 1)],
            "char_height_px": round(self.char_height_px, 2),
            "estimated_depth_m": round(self.estimated_depth_m, 3),
            "estimated_z_m": round(self.estimated_z_m, 3),
            "accepted": self.accepted,
            "reject_reason": self.reject_reason,
            "sign_category": self.sign_category,
        }


@dataclass
class SpotterFrameResult:
    """Per-frame output of VisualSignSpotter."""

    frame_gated: bool
    gate_reason: Optional[str]
    angular_speed_rad_s: float
    sharpness_score: float
    inference_ms: float
    detections: List[SpottedSign] = field(default_factory=list)

    @property
    def accepted_signs(self) -> List[SpottedSign]:
        return [d for d in self.detections if d.accepted]


def _load_default_rapidocr() -> Callable[[np.ndarray], Any]:
    """Instantiate RapidOCR using either rapidocr_onnxruntime or rapidocr."""
    try:
        from rapidocr_onnxruntime import RapidOCR as RapidOCROrt  # type: ignore

        return RapidOCROrt()
    except ImportError:
        from rapidocr import RapidOCR as RapidOCRUnified  # type: ignore

        return RapidOCRUnified()


def _parse_rapidocr_raw(raw_out: Any) -> List[Tuple[List[Tuple[float, float]], str, float]]:
    """Normalize outputs across rapidocr_onnxruntime (tuple) and rapidocr v2/v3 (object)."""
    if raw_out is None:
        return []
    # rapidocr v2/v3 RapidOCROutput object
    if hasattr(raw_out, "boxes") and hasattr(raw_out, "txts"):
        boxes = getattr(raw_out, "boxes", None)
        txts = getattr(raw_out, "txts", None)
        scores = getattr(raw_out, "scores", None)
        if boxes is None or txts is None:
            return []
        parsed: List[Tuple[List[Tuple[float, float]], str, float]] = []
        for idx, txt in enumerate(txts):
            b_arr = boxes[idx]
            poly = [(float(pt[0]), float(pt[1])) for pt in b_arr]
            sc = float(scores[idx]) if scores is not None and idx < len(scores) else 0.0
            parsed.append((poly, str(txt), sc))
        return parsed

    # rapidocr_onnxruntime returns (result_list, elapse_list)
    items = raw_out[0] if isinstance(raw_out, tuple) else raw_out
    if not items:
        return []
    parsed = []
    for entry in items:
        if entry is None or len(entry) < 3:
            continue
        box_raw, txt_raw, sc_raw = entry[0], entry[1], entry[2]
        poly = [(float(pt[0]), float(pt[1])) for pt in box_raw]
        parsed.append((poly, str(txt_raw), float(sc_raw)))
    return parsed


def compute_hybrid_sharpness(gray: np.ndarray, grid_rows: int = 4, grid_cols: int = 6) -> float:
    """Compute blur metric robust to smooth synthetic corridor walls.

    Combines full-frame Laplacian variance with 0.45 * 95th-percentile tile Laplacian
    variance so smooth Gazebo walls with one small sharp doorplate pass, while
    genuinely motion-blurred frames or completely blank walls are scored accurately.
    """
    lap = cv2.Laplacian(gray, cv2.CV_64F)
    full_var = float(lap.var())
    h, w = gray.shape[:2]
    if h < grid_rows * 8 or w < grid_cols * 8:
        return full_var
    rh = h // grid_rows
    cw = w // grid_cols
    tile_vars: List[float] = []
    for r in range(grid_rows):
        for c in range(grid_cols):
            patch = lap[r * rh : (r + 1) * rh, c * cw : (c + 1) * cw]
            tile_vars.append(float(patch.var()))
    p95_tile = float(np.percentile(tile_vars, 95))
    return max(full_var, 0.45 * p95_tile)


class VisualSignSpotter:
    """Zero-training RapidOCR doorplate & floor-sign extractor with 3D geometric filtering."""

    def __init__(
        self,
        camera: Optional[CameraGeometry] = None,
        min_sign_z_m: float = 1.10,
        max_sign_z_m: float = 2.35,
        max_angular_vel_rad_s: float = 0.35,
        min_laplacian_var: float = 25.0,
        max_room_number: int = 40,
        min_char_height_px: float = 8.0,
        corridor_half_width_m: Optional[float] = None,
        ocr_engine: Optional[Callable[[np.ndarray], Any]] = None,
        has_separate_ground_floor: bool = False,
    ) -> None:
        self.camera = camera if camera is not None else CameraGeometry.from_hfov()
        self.min_sign_z_m = float(min_sign_z_m)
        self.max_sign_z_m = float(max_sign_z_m)
        self.max_angular_vel_rad_s = float(max_angular_vel_rad_s)
        self.min_laplacian_var = float(min_laplacian_var)
        self.max_room_number = int(max_room_number)
        self.min_char_height_px = float(min_char_height_px)
        self.corridor_half_width_m = corridor_half_width_m
        self.explicit_grammar = ExplicitFloorGrammar(
            has_separate_ground_floor=has_separate_ground_floor
        )
        self._ocr_engine = ocr_engine if ocr_engine is not None else _load_default_rapidocr()

    @staticmethod
    def _angular_speed(omega: Optional[Union[float, Sequence[float]]]) -> float:
        if omega is None:
            return 0.0
        if isinstance(omega, (int, float)):
            val = abs(float(omega))
            return val if math.isfinite(val) else float("inf")
        sq = sum(float(v) * float(v) for v in omega)
        val = math.sqrt(sq)
        return val if math.isfinite(val) else float("inf")

    @staticmethod
    def _polygon_geometry(poly: Sequence[Tuple[float, float]]) -> Tuple[float, float, float, float]:
        """Return (u_center, v_center, box_width_px, glyph_height_px) from 4-point OCR quad."""
        pts = np.asarray(poly, dtype=np.float64)
        uc = float(np.mean(pts[:, 0]))
        vc = float(np.mean(pts[:, 1]))
        if pts.shape[0] >= 4:
            e_top = float(np.linalg.norm(pts[1] - pts[0]))
            e_bottom = float(np.linalg.norm(pts[2] - pts[3]))
            e_left = float(np.linalg.norm(pts[3] - pts[0]))
            e_right = float(np.linalg.norm(pts[2] - pts[1]))
            horiz = 0.5 * (e_top + e_bottom)
            vert = 0.5 * (e_left + e_right)
            width_px = max(horiz, vert)
            line_h_px = min(horiz, vert) if width_px > 1.2 * min(horiz, vert) else vert
        else:
            width_px = float(np.max(pts[:, 0]) - np.min(pts[:, 0]))
            line_h_px = float(np.max(pts[:, 1]) - np.min(pts[:, 1]))
        # DBNet detector boxes carry ~16% vertical padding around glyph strokes
        glyph_h_px = max(1.0, 0.84 * line_h_px)
        return uc, vc, max(1.0, width_px), glyph_h_px

    def estimate_sign_depth_and_height(
        self,
        uc: float,
        vc: float,
        glyph_h_px: float,
        camera: Optional[CameraGeometry] = None,
        wall_distance_m: Optional[float] = None,
        depth_image: Optional[np.ndarray] = None,
    ) -> Tuple[float, float]:
        """Compute optical depth Z_opt (m) and physical mounting height z_sign (m)."""
        cam = camera if camera is not None else self.camera
        xn = (uc - cam.cx) / cam.fx
        yn = (vc - cam.cy) / cam.fy
        theta = cam.camera_pitch_rad

        # Ray components in level world frame (forward, right, up) per unit optical depth Z_opt
        r_fwd = math.cos(theta) - yn * math.sin(theta)
        r_up = -math.sin(theta) - yn * math.cos(theta)

        z_opt: Optional[float] = None
        if depth_image is not None:
            ui = int(round(uc))
            vi = int(round(vc))
            if 0 <= vi < depth_image.shape[0] and 0 <= ui < depth_image.shape[1]:
                raw_d = float(depth_image[vi, ui])
                if depth_image.dtype == np.uint16:
                    raw_d *= 0.001
                if math.isfinite(raw_d) and 0.30 <= raw_d <= 12.0:
                    z_opt = raw_d

        if z_opt is None and wall_distance_m is not None and wall_distance_m > 0.25:
            # wall_distance_m is horizontal forward distance to the wall plane
            z_opt = float(wall_distance_m) / max(0.25, r_fwd)

        if z_opt is None:
            # Monocular scale from apparent character height (f_y cancels in z_sign at small pitch!)
            scale_depth = (cam.fy * cam.nominal_char_height_m) / max(glyph_h_px, 4.0)
            if self.corridor_half_width_m is not None and abs(xn) > 0.22:
                side_wall_z = self.corridor_half_width_m / abs(xn)
                if 0.5 <= side_wall_z <= 6.0:
                    scale_depth = 0.70 * scale_depth + 0.30 * side_wall_z
            z_opt = float(np.clip(scale_depth, 0.45, 7.50))

        z_sign = cam.camera_height_m + z_opt * r_up
        horiz_dist = z_opt * max(0.1, math.hypot(r_fwd, xn))
        return horiz_dist, z_sign

    @staticmethod
    def _contains_distractor_keyword(raw_text: str) -> bool:
        up = raw_text.strip().upper()
        if _REGEX_DECIMAL_OR_UNIT.search(up):
            return True
        for kw in _DISTRACTOR_KEYWORDS:
            if kw in up:
                return True
        return False

    def _classify_and_validate_text(self, raw_text: str, norm_text: str) -> Tuple[str, Optional[str]]:
        """Return (sign_category, reject_reason_if_any)."""
        if not norm_text:
            return "DISTRACTOR", "empty_text"
        if self._contains_distractor_keyword(raw_text):
            return "DISTRACTOR", "distractor_keyword"

        # 1. Explicit floor plaque (B2, B1, G, L1, 2F, 3F, 二层)
        if self.explicit_grammar.exact_parse_floor(norm_text) is not None:
            return "EXPLICIT", None

        # 2. Room doorplate candidate (3/4-digit or Letter+3-digit with room suffix 01..max_room)
        if _REGEX_ROOM_CANDIDATE.fullmatch(norm_text):
            room_num = int(norm_text[-2:])
            if 1 <= room_num <= self.max_room_number:
                return "ROOM", None
            return "DISTRACTOR", f"invalid_room_suffix_{room_num:02d}"

        return "DISTRACTOR", "non_doorplate_pattern"

    def spot(
        self,
        image_bgr: np.ndarray,
        angular_vel_rad_s: Optional[Union[float, Sequence[float]]] = None,
        wall_distance_m: Optional[float] = None,
        depth_image: Optional[np.ndarray] = None,
        camera_override: Optional[CameraGeometry] = None,
        enable_height_filter: bool = True,
    ) -> SpotterFrameResult:
        """Run blur gate, RapidOCR, semantic distractor filter, and 3D height gate on one BGR frame."""
        t0 = time.perf_counter()
        omega = self._angular_speed(angular_vel_rad_s)
        if omega >= self.max_angular_vel_rad_s:
            return SpotterFrameResult(
                frame_gated=True,
                gate_reason=f"angular_velocity_exceeded({omega:.3f}>={self.max_angular_vel_rad_s:.2f})",
                angular_speed_rad_s=omega,
                sharpness_score=0.0,
                inference_ms=(time.perf_counter() - t0) * 1000.0,
            )

        if image_bgr is None or image_bgr.size == 0:
            return SpotterFrameResult(
                frame_gated=True,
                gate_reason="empty_image",
                angular_speed_rad_s=omega,
                sharpness_score=0.0,
                inference_ms=0.0,
            )

        gray = (
            cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
            if image_bgr.ndim == 3
            else image_bgr
        )
        sharpness = compute_hybrid_sharpness(gray)
        if sharpness < self.min_laplacian_var:
            return SpotterFrameResult(
                frame_gated=True,
                gate_reason=f"low_sharpness({sharpness:.1f}<{self.min_laplacian_var:.1f})",
                angular_speed_rad_s=omega,
                sharpness_score=sharpness,
                inference_ms=(time.perf_counter() - t0) * 1000.0,
            )

        raw_ocr = self._ocr_engine(image_bgr)
        parsed_entries = _parse_rapidocr_raw(raw_ocr)

        # First pass: collect geometry and flag boxes with explicit distractor keywords
        pre_items: List[Tuple[List[Tuple[float, float]], str, float, float, float, float, float, bool]] = []
        distractor_anchors: List[Tuple[float, float, float]] = []  # (uc, vc, radius_px)
        for poly, raw_txt, score in parsed_entries:
            uc, vc, w_px, gh_px = self._polygon_geometry(poly)
            has_kw = self._contains_distractor_keyword(raw_txt)
            pre_items.append((poly, raw_txt, score, uc, vc, w_px, gh_px, has_kw))
            if has_kw:
                distractor_anchors.append((uc, vc, 2.4 * max(w_px, gh_px)))

        # Second pass: spatial-context check + regex/grammar validation + 3D height check
        detections: List[SpottedSign] = []
        for poly, raw_txt, score, uc, vc, w_px, gh_px, has_kw in pre_items:
            norm_txt = normalize_sign_text(raw_txt)
            est_depth, est_z = self.estimate_sign_depth_and_height(
                uc=uc,
                vc=vc,
                glyph_h_px=gh_px,
                camera=camera_override,
                wall_distance_m=wall_distance_m,
                depth_image=depth_image,
            )
            cat, reject_reason = self._classify_and_validate_text(raw_txt, norm_txt)

            # Check if a numeric token is physically part of a split multi-box distractor plaque
            # (e.g. "配电箱" + "308" or "消防" + "119" or "全场" + "199")
            if reject_reason is None and not has_kw and distractor_anchors:
                for ax, ay, rad in distractor_anchors:
                    if math.hypot(uc - ax, vc - ay) <= rad:
                        cat = "DISTRACTOR"
                        reject_reason = "adjacent_distractor_plaque"
                        break

            if reject_reason is None and gh_px < self.min_char_height_px:
                reject_reason = f"char_too_small({gh_px:.1f}px)"

            if reject_reason is None and enable_height_filter:
                if not (self.min_sign_z_m <= est_z <= self.max_sign_z_m):
                    reject_reason = (
                        f"height_out_of_bounds(z={est_z:.2f}m not in "
                        f"[{self.min_sign_z_m:.2f},{self.max_sign_z_m:.2f}])"
                    )

            detections.append(
                SpottedSign(
                    raw_text=raw_txt,
                    normalized_text=norm_txt,
                    ocr_score=score,
                    bbox=poly,
                    center_uv=(uc, vc),
                    char_height_px=gh_px,
                    estimated_depth_m=est_depth,
                    estimated_z_m=est_z,
                    accepted=(reject_reason is None),
                    reject_reason=reject_reason,
                    sign_category=cat if reject_reason is None else "DISTRACTOR",
                )
            )

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return SpotterFrameResult(
            frame_gated=False,
            gate_reason=None,
            angular_speed_rad_s=omega,
            sharpness_score=sharpness,
            inference_ms=elapsed_ms,
            detections=detections,
        )

    @staticmethod
    def _place_label_rect(
        preferred_xy: Tuple[int, int],
        box_w: int,
        box_h: int,
        placed: List[Tuple[int, int, int, int]],
        img_w: int,
        img_h: int,
        protected: Sequence[Tuple[int, int, int, int]] = (),
        pad: int = 4,
    ) -> Tuple[int, int, int, int]:
        """Greedy non-overlapping label rectangle placement clamped inside image bounds."""

        def clamp(x: int, y: int) -> Tuple[int, int, int, int]:
            x0 = max(4, min(img_w - box_w - 4, x))
            y0 = max(4, min(img_h - box_h - 4, y))
            return (x0, y0, x0 + box_w, y0 + box_h)

        def overlaps(a: Tuple[int, int, int, int], b: Tuple[int, int, int, int]) -> bool:
            return not (a[2] + pad <= b[0] or b[2] + pad <= a[0] or a[3] + pad <= b[1] or b[3] + pad <= a[1])

        px, py = preferred_xy
        # Try preferred spot first, then expand outward vertically/horizontally
        candidates: List[Tuple[int, int]] = [(px, py)]
        step_y = box_h + 6
        step_x = max(24, box_w // 2)
        for k in range(1, 14):
            candidates.append((px, py + k * step_y))
            candidates.append((px, py - k * step_y))
        for dx in (step_x, -step_x, 2 * step_x, -2 * step_x):
            for dy in (0, step_y, -step_y, 2 * step_y, -2 * step_y):
                candidates.append((px + dx, py + dy))

        obstacles = list(protected) + list(placed)
        best_rect = clamp(px, py)
        best_area = float("inf")
        for cx, cy in candidates:
            rect = clamp(cx, cy)
            if not any(overlaps(rect, ob) for ob in obstacles):
                placed.append(rect)
                return rect
            # Track minimum total overlap area fallback if extremely crowded
            ov_area = 0.0
            for ob in obstacles:
                ix = max(0, min(rect[2], ob[2]) - max(rect[0], ob[0]))
                iy = max(0, min(rect[3], ob[3]) - max(rect[1], ob[1]))
                ov_area += float(ix * iy)
            if ov_area < best_area:
                best_area = ov_area
                best_rect = rect

        placed.append(best_rect)
        return best_rect

    @staticmethod
    def _resolve_candidate_floors(
        sprt_status: Optional[Dict[str, Any]],
        candidate_floors: Optional[Sequence[int]] = None,
    ) -> Tuple[int, ...]:
        """Resolve which floors to draw in the HUD posterior bar panel."""
        if candidate_floors is not None:
            return tuple(int(f) for f in candidate_floors)
        if not sprt_status:
            return (1, 2, 3)
        chosen: List[int] = []
        locked = sprt_status.get("locked_floor")
        if locked is not None:
            chosen.append(int(locked))
        top3 = sprt_status.get("posterior_top3") or []
        for entry in top3:
            if isinstance(entry, (list, tuple)) and len(entry) >= 1:
                fl = int(entry[0])
                if fl not in chosen:
                    chosen.append(fl)
        if not chosen:
            fp = sprt_status.get("floor_posterior") or {}
            if fp:
                ranked = sorted(fp.items(), key=lambda kv: float(kv[1]), reverse=True)
                chosen = [int(k) for k, _ in ranked[:3]]
        for fallback in (1, 2, 3):
            if len(chosen) >= 3:
                break
            if fallback not in chosen:
                chosen.append(fallback)
        return tuple(sorted(chosen[:3]))

    @staticmethod
    def draw_hud_overlay(
        image_bgr: np.ndarray,
        frame_result: SpotterFrameResult,
        sprt_status: Optional[Dict[str, Any]] = None,
        candidate_floors: Optional[Sequence[int]] = None,
    ) -> np.ndarray:
        """Render clean visual HUD with OCR boxes, de-overlapped labels, and SPRT probability bars."""
        vis = image_bgr.copy()
        img_h, img_w = vis.shape[:2]
        placed_rects: List[Tuple[int, int, int, int]] = []
        protected_rects: List[Tuple[int, int, int, int]] = []
        resolved_floors = VisualSignSpotter._resolve_candidate_floors(sprt_status, candidate_floors)

        if sprt_status is not None:
            panel_w, panel_h = 270, 38 + 26 * len(resolved_floors) + 28
            protected_rects.append((10, 10, 10 + panel_w, 10 + panel_h))

        # Draw polygons first so labels sit cleanly on top with leader lines when nudged
        font = cv2.FONT_HERSHEY_SIMPLEX
        font_scale = 0.46
        thickness = 1
        label_specs: List[Tuple[SpottedSign, Tuple[int, int, int], str, Tuple[int, int]]] = []

        # Prioritize accepted signs first so they get the closest label spots
        ordered_dets = sorted(
            frame_result.detections,
            key=lambda d: (0 if d.accepted else 1, -float(d.char_height_px)),
        )
        for det in ordered_dets:
            pts = np.array(det.bbox, dtype=np.int32).reshape((-1, 1, 2))
            color = (40, 220, 60) if det.accepted else (40, 70, 235)
            cv2.polylines(vis, [pts], isClosed=True, color=color, thickness=2)
            bx0 = int(min(p[0] for p in det.bbox))
            by0 = int(min(p[1] for p in det.bbox))
            if det.accepted:
                tag = f"{det.normalized_text} z={det.estimated_z_m:.2f}m"
            else:
                short_txt = det.normalized_text if det.normalized_text else "?"
                tag = f"REJ({short_txt}): z={det.estimated_z_m:.2f}m"
            label_specs.append((det, color, tag, (bx0, by0)))

        # Place de-overlapped label pills with opaque dark backing + thin leader lines when nudged
        for det, color, tag, (bx0, by0) in label_specs:
            (tw, th), baseline = cv2.getTextSize(tag, font, font_scale, thickness)
            pill_w = tw + 10
            pill_h = th + baseline + 8
            pref_x = bx0
            pref_y = by0 - pill_h - 4
            rx0, ry0, rx1, ry1 = VisualSignSpotter._place_label_rect(
                preferred_xy=(pref_x, pref_y),
                box_w=pill_w,
                box_h=pill_h,
                placed=placed_rects,
                img_w=img_w,
                img_h=img_h,
                protected=protected_rects,
            )
            # Draw subtle leader line if label moved away from its anchor box
            anchor_x = int(np.clip(det.center_uv[0], 0, img_w - 1))
            anchor_y = int(np.clip(by0, 0, img_h - 1))
            pill_cx = (rx0 + rx1) // 2
            pill_cy = (ry0 + ry1) // 2
            if math.hypot(pill_cx - bx0 - pill_w * 0.5, pill_cy - (by0 - pill_h * 0.5)) > 14.0:
                near_x = int(np.clip(anchor_x, rx0, rx1))
                near_y = int(np.clip(anchor_y, ry0, ry1))
                cv2.line(vis, (anchor_x, anchor_y), (near_x, near_y), color, 1, cv2.LINE_AA)

            cv2.rectangle(vis, (rx0, ry0), (rx1, ry1), (18, 22, 28), -1)
            cv2.rectangle(vis, (rx0, ry0), (rx1, ry1), color, 1)
            cv2.putText(
                vis,
                tag,
                (rx0 + 5, ry1 - baseline - 4),
                font,
                font_scale,
                color,
                thickness,
                cv2.LINE_AA,
            )

        if sprt_status is not None:
            panel_w, panel_h = 270, 38 + 26 * len(resolved_floors) + 28
            overlay = vis.copy()
            cv2.rectangle(overlay, (10, 10), (10 + panel_w, 10 + panel_h), (20, 24, 30), -1)
            cv2.addWeighted(overlay, 0.78, vis, 0.22, 0, vis)

            state = sprt_status.get("state", "PENDING")
            locked = sprt_status.get("locked_floor")
            n_signs = sprt_status.get("num_independent_signs", 0)
            gram = sprt_status.get("inferred_grammar", "-")
            conflict_veto = bool(sprt_status.get("conflict_veto", False))
            if state == "LOCKED":
                hdr_color = (60, 235, 90)
                hdr_txt = f"LOCKED: {locked}F ({n_signs} signs)"
            elif conflict_veto:
                hdr_color = (40, 80, 245)
                hdr_txt = f"CONFLICT VETO ({n_signs} signs)"
            elif state == "PENDING_TRANSIT":
                hdr_color = (40, 175, 255)
                hdr_txt = f"TRANSIT ({n_signs}/2 signs)"
            else:
                hdr_color = (50, 200, 255)
                hdr_txt = f"PENDING ({n_signs}/2 signs)"
            cv2.putText(
                vis, hdr_txt, (20, 34), cv2.FONT_HERSHEY_SIMPLEX, 0.58, hdr_color, 2, cv2.LINE_AA
            )
            floor_post: Dict[int, float] = sprt_status.get("floor_posterior", {})
            for idx, fl in enumerate(resolved_floors):
                prob = float(floor_post.get(fl, 0.0))
                y_row = 58 + idx * 26
                lbl = f"P({fl}F)" if fl > 0 else f"P(B{abs(fl)})"
                cv2.putText(
                    vis, lbl, (20, y_row), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (230, 230, 230), 1, cv2.LINE_AA
                )
                bar_x0, bar_w_max = 78, 125
                cv2.rectangle(vis, (bar_x0, y_row - 12), (bar_x0 + bar_w_max, y_row + 2), (70, 75, 85), -1)
                fill_w = int(round(bar_w_max * min(1.0, max(0.0, prob))))
                bar_col = (50, 225, 85) if prob >= 0.90 else (60, 185, 250)
                if fill_w > 0:
                    cv2.rectangle(vis, (bar_x0, y_row - 12), (bar_x0 + fill_w, y_row + 2), bar_col, -1)
                cv2.putText(
                    vis,
                    f"{prob * 100:4.1f}%",
                    (bar_x0 + bar_w_max + 8, y_row),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.45,
                    (240, 240, 240),
                    1,
                    cv2.LINE_AA,
                )
            cv2.putText(
                vis,
                f"Grammar: {gram}",
                (20, 58 + len(resolved_floors) * 26 + 4),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.44,
                (190, 210, 230),
                1,
                cv2.LINE_AA,
            )
        return vis
