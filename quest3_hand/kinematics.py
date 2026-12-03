"""
Anatomical signed sagittal flexion geometry, gimbal-lock-free 3D forward kinematics,
and lightweight OpenCV 3D skeleton rendering for both Left and Right hands.
"""
import math
import cv2
import numpy as np

FINGER_NAMES = ["Index", "Middle", "Ring", "Pinky"]
FINGER_COLORS = [(80, 220, 255), (100, 255, 110), (255, 195, 65), (210, 115, 255)]
FINGER_CHAINS = np.array([[0, j, j + 1, j + 2, j + 3] for j in (5, 9, 13, 17)])


def signed_finger_joints(xyz: np.ndarray) -> np.ndarray:
    """Right-hand sagittal angles relative to the palm, with hyper-extension below zero."""
    bones = np.diff(xyz[:, FINGER_CHAINS], axis=2)
    normal = np.cross(xyz[:, 5] - xyz[:, 0], xyz[:, 17] - xyz[:, 0])
    normal /= np.linalg.norm(normal, axis=1, keepdims=True).clip(1e-6)
    rays = bones[:, :, 0]
    planar = rays - np.sum(rays * normal[:, None], axis=-1, keepdims=True) * normal[:, None]
    planar /= np.linalg.norm(planar, axis=-1, keepdims=True).clip(1e-6)
    phalanges = bones[:, :, 1:]
    elevation = np.degrees(
        np.arctan2(
            np.einsum("bfjk,bk->bfj", phalanges, normal),
            np.einsum("bfjk,bfk->bfj", phalanges, planar),
        )
    )
    joint = np.diff(np.concatenate((np.zeros_like(elevation[:, :, :1]), elevation), axis=-1), axis=-1)
    return (joint + 180.0) % 360.0 - 180.0


def signed_flexion(xyz: np.ndarray):
    """Weighted sagittal finger curl (`0.35*MCP + 0.45*PIP + 0.20*DIP`) and PIP angle."""
    joint = signed_finger_joints(xyz)
    curl = np.sum(joint * np.array([0.35, 0.45, 0.20], dtype=joint.dtype), axis=-1)
    return curl, joint[:, :, 1]


def compute_signed_splay_deg(xyz: np.ndarray) -> np.ndarray:
    """Signed inter-finger splay in the palm plane (Index-Mid, Mid-Ring, Ring-Pinky)."""
    normal = np.cross(xyz[:, 5] - xyz[:, 0], xyz[:, 17] - xyz[:, 0])
    normal /= np.linalg.norm(normal, axis=1, keepdims=True).clip(1e-6)
    prox = np.stack([xyz[:, j + 1] - xyz[:, j] for j in (5, 9, 13, 17)], axis=1)
    prox_p = prox - np.sum(prox * normal[:, None], axis=-1, keepdims=True) * normal[:, None]
    prox_p /= np.linalg.norm(prox_p, axis=-1, keepdims=True).clip(1e-6)
    cols = []
    for k in range(3):
        a, b = prox_p[:, k], prox_p[:, k + 1]
        sin_v = np.sum(np.cross(a, b) * normal, axis=-1)
        cos_v = np.sum(a * b, axis=-1)
        cols.append(np.degrees(np.arctan2(sin_v, cos_v)))
    return np.clip(np.stack(cols, axis=1), -50.0, 50.0).astype(np.float32)


def thumb_angles_distances(xyz: np.ndarray) -> np.ndarray:
    """Signed thumb MCP/IP bend toward the palm and four thumb-tip distances in mm."""
    cmc, mcp, ip, tip = np.moveaxis(xyz[..., 1:5, :], -2, 0)
    direction = mcp - cmc
    inward = xyz[..., [5, 9, 13, 17], :].mean(axis=-2) - mcp
    axis = np.cross(direction, inward)
    axis /= np.linalg.norm(axis, axis=-1, keepdims=True).clip(1e-6)
    segments = np.stack((direction, ip - mcp, tip - ip), axis=-2)
    planar = segments - (segments * axis[..., None, :]).sum(-1, keepdims=True) * axis[..., None, :]
    vectors = np.cross(planar[..., :2, :], planar[..., 1:, :])
    turns = np.degrees(
        np.arctan2((vectors * axis[..., None, :]).sum(-1), (planar[..., :2, :] * planar[..., 1:, :]).sum(-1))
    )
    bend = turns[..., 0] * 0.55 + turns[..., 1] * 0.45
    distance = np.linalg.norm(xyz[..., [8, 12, 16, 20], :] - tip[..., None, :], axis=-1).clip(0.0, 120.0)
    return np.concatenate((bend[..., None], distance), axis=-1)


def fk_clean4(
    curl_deg: np.ndarray,
    joint_deg: np.ndarray,
    splay_deg: np.ndarray,
    side: str = "right",
) -> np.ndarray:
    """
    21-joint 3D Forward Kinematics for Left or Right hand:
      - Curl-damped splay eliminates pinky gimbal-lock twist when fingers flex
      - Calm resting thumb pose on controller (4-finger focus)
    """
    pts = np.zeros((21, 3), dtype=np.float32)
    pts[0] = [0.0, 0.0, 0.0]
    pts[1] = [-2.6, 2.2, -0.5]
    pts[2] = [-4.4, 4.9, -1.3]
    pts[3] = [-4.9, 7.3, -1.9]
    pts[4] = [-4.0, 9.1, -2.4]

    mcp_bases = [
        np.array([-3.1, 8.7, 0.0], np.float32),
        np.array([-0.9, 9.2, 0.2], np.float32),
        np.array([1.3, 8.7, 0.1], np.float32),
        np.array([3.3, 7.8, -0.2], np.float32),
    ]
    bone_lens = [(4.1, 2.5, 1.9), (4.6, 2.9, 2.0), (4.3, 2.6, 1.9), (3.4, 2.0, 1.6)]

    c_norm = np.clip((curl_deg + 5.0) / 55.0, 0.0, 1.0)
    sp0 = math.radians(float(np.clip(splay_deg[0], -2.0, 20.0)) * (1.0 - 0.88 * float(max(c_norm[0], c_norm[1]))))
    sp1 = math.radians(float(np.clip(splay_deg[1], -2.0, 15.0)) * (1.0 - 0.88 * float(max(c_norm[1], c_norm[2]))))
    sp2 = math.radians(float(np.clip(splay_deg[2], -2.0, 16.0)) * (1.0 - 0.88 * float(max(c_norm[2], c_norm[3]))))
    yaws = [-(0.06 + sp0), 0.0, +(0.05 + sp1), +(0.10 + sp1 * 0.55 + sp2 * 0.75)]

    ja = joint_deg.reshape(4, 3)
    for fi in range(4):
        b0 = 5 + fi * 4
        mcp = mcp_bases[fi]
        pts[b0] = mcp
        a_mcp = math.radians(float(np.clip(ja[fi, 0], -18.0, 90.0)))
        a_pip = math.radians(float(np.clip(ja[fi, 1], -10.0, 105.0)))
        a_dip = math.radians(float(np.clip(ja[fi, 2], -10.0, 80.0)))
        yaw = yaws[fi]
        fwd_xy = np.array([math.sin(yaw), math.cos(yaw), 0.0], np.float32)
        inward = np.array([0.0, 0.0, -1.0], np.float32)
        cur = mcp.copy()
        for seg, (bone_l, phi) in enumerate(zip(bone_lens[fi], [a_mcp, a_mcp + a_pip, a_mcp + a_pip + a_dip])):
            cur = cur + bone_l * (math.cos(phi) * fwd_xy + math.sin(phi) * inward)
            pts[b0 + 1 + seg] = cur

    if side == "left":
        pts[:, 0] *= -1.0
    return pts


def render_hand_3d(pts: np.ndarray, side: str = "right", w: int = 340, h: int = 340, pitch_deg: float = 20.0) -> np.ndarray:
    """Render 21-joint 3D skeleton onto a BGR OpenCV image."""
    yaw_deg = +46.0 if side == "left" else -46.0
    title = f"V5 Live 3D {'LEFT' if side == 'left' else 'RIGHT'} Hand"
    canvas = np.zeros((h, w, 3), dtype=np.uint8)
    grad = np.linspace(18, 34, h, dtype=np.uint8)[:, None]
    canvas[:, :, 0], canvas[:, :, 1], canvas[:, :, 2] = grad, grad + 3, grad + 6

    p = pts - np.array([0.0, 7.5, -2.0], dtype=np.float32)
    ry, rx = math.radians(yaw_deg), math.radians(pitch_deg)
    cy, sy, cx, sx = math.cos(ry), math.sin(ry), math.cos(rx), math.sin(rx)
    rot = np.array([[1, 0, 0], [0, cx, -sx], [0, sx, cx]], np.float32) @ np.array(
        [[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]], np.float32
    )
    cam_dist, focal = 32.0, min(w, h) * 1.45

    def project(pts3):
        pr = pts3 @ rot.T
        z = np.maximum(pr[:, 2] + cam_dist, 2.0)
        return np.stack([(pr[:, 0] / z) * focal + w * 0.5, (-pr[:, 1] / z) * focal + h * 0.54, z], axis=1)

    for g in range(-12, 13, 4):
        for a, b in (([g, -8.5, -12], [g, -8.5, 12]), ([-12, -8.5, g], [12, -8.5, g])):
            ab = project(np.array([a, b], np.float32))
            cv2.line(canvas, (int(ab[0, 0]), int(ab[0, 1])), (int(ab[1, 0]), int(ab[1, 1])), (38, 44, 52), 1, cv2.LINE_AA)

    proj = project(p)
    ov = canvas.copy()
    cv2.fillPoly(ov, [proj[[0, 1, 5, 9, 13, 17], :2].astype(np.int32)], (75, 95, 115) if side == "left" else (65, 85, 105))
    cv2.addWeighted(ov, 0.45, canvas, 0.55, 0, canvas)

    bones = [
        (a, b, (150, 170, 190), 3)
        for a, b in [(0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (0, 9), (0, 13), (0, 17), (5, 9), (9, 13), (13, 17)]
    ]
    for fi in range(4):
        b0 = 5 + fi * 4
        col = FINGER_COLORS[fi]
        bones += [(b0, b0 + 1, col, 6), (b0 + 1, b0 + 2, col, 5), (b0 + 2, b0 + 3, col, 4)]
    bones.sort(key=lambda item: -(proj[item[0], 2] + proj[item[1], 2]))

    for a, b, col, thick in bones:
        shade = float(np.clip(1.25 - (0.5 * (proj[a, 2] + proj[b, 2]) - 20.0) / 35.0, 0.45, 1.15))
        c_sh = tuple(int(np.clip(ch * shade, 0, 255)) for ch in col)
        cv2.line(canvas, (int(proj[a, 0]), int(proj[a, 1])), (int(proj[b, 0]), int(proj[b, 1])), c_sh, thick, cv2.LINE_AA)
    for idx in np.argsort(-proj[:, 2]):
        is_tip = idx in (4, 8, 12, 16, 20)
        cv2.circle(
            canvas,
            (int(proj[idx, 0]), int(proj[idx, 1])),
            5 if is_tip else 3,
            (240, 245, 255) if is_tip else (195, 205, 215),
            -1,
            cv2.LINE_AA,
        )

    cv2.rectangle(canvas, (0, 0), (w, 34), (18, 22, 28), -1)
    hcol = (120, 220, 255) if side == "left" else (120, 255, 170)
    cv2.putText(canvas, title, (10, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.50, hcol, 1, cv2.LINE_AA)
    return canvas
