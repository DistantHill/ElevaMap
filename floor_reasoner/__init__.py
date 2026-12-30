"""Zero-training visual doorplate spotter and pluggable-grammar SPRT floor reasoner."""

from .odin1_calib_loader import (
    ODIN1_CLOUD_RAW_DTYPE,
    Odin1Calibration,
    Odin1Undistorter,
    load_odin1_calibration,
    parse_odin1_cloud_raw,
    refine_detections_with_odin1_3d,
    stamp_to_sec,
)
from .sprt_floor_reasoner import (
    ExplicitFloorGrammar,
    FFRRGrammar,
    FRRGrammar,
    GrammarPlugin,
    PFRRGrammar,
    SignRecord,
    SPRTFloorReasoner,
    build_default_grammars,
    normalize_sign_text,
)
from .visual_sign_spotter import (
    CameraGeometry,
    SpottedSign,
    SpotterFrameResult,
    VisualSignSpotter,
)

__all__ = [
    "CameraGeometry",
    "ExplicitFloorGrammar",
    "FFRRGrammar",
    "FRRGrammar",
    "GrammarPlugin",
    "ODIN1_CLOUD_RAW_DTYPE",
    "Odin1Calibration",
    "Odin1Undistorter",
    "PFRRGrammar",
    "SPRTFloorReasoner",
    "SignRecord",
    "SpottedSign",
    "SpotterFrameResult",
    "VisualSignSpotter",
    "build_default_grammars",
    "load_odin1_calibration",
    "normalize_sign_text",
    "parse_odin1_cloud_raw",
    "refine_detections_with_odin1_3d",
    "stamp_to_sec",
]
