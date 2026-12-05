"""Quest 3 + ESP32 IR 4-Finger Hand Tracking (V6)."""

from .filtering import (
    DEFAULT_SIGMA_TAU,
    VelocityAdaptiveSpring,
    calibrate_sigma,
    gate_splay_by_curl,
    sigma_to_confidence,
)
from .kinematics import (
    FINGER_COLORS,
    FINGER_NAMES,
    compute_signed_splay_deg,
    fk_clean4,
    render_hand_3d,
    signed_finger_joints,
    signed_flexion,
    thumb_angles_distances,
)

__all__ = [
    "FINGER_NAMES",
    "FINGER_COLORS",
    "DEFAULT_SIGMA_TAU",
    "VelocityAdaptiveSpring",
    "calibrate_sigma",
    "gate_splay_by_curl",
    "sigma_to_confidence",
    "signed_finger_joints",
    "signed_flexion",
    "compute_signed_splay_deg",
    "thumb_angles_distances",
    "fk_clean4",
    "render_hand_3d",
]
