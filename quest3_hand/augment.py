"""
IR foreground segmentation and GPU-vectorized domain randomization augmentations
for Quest 3 + ESP32 hand-tracking training.
"""
import math
import cv2
import numpy as np


def segment_foreground_ir(gray_u8: np.ndarray) -> np.ndarray:
    """
    Segment the near-field IR-illuminated foreground (Quest 3 controller + fingers)
    from far room background in a (H, W) uint8 IR frame.
    Returns soft float32 alpha mask in [0, 1].
    """
    h, w = gray_u8.shape
    blur = cv2.GaussianBlur(gray_u8, (5, 5), 0)
    otsu_t, _ = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    thr = int(np.clip(otsu_t * 0.62, 42, 95))
    bw = (blur >= thr).astype(np.uint8)

    # Always preserve the rigid Quest 3 controller anchor region in bottom-left
    ctrl_anchor = np.zeros((h, w), dtype=np.uint8)
    cv2.ellipse(ctrl_anchor, (int(w * 0.22), int(h * 0.78)), (int(w * 0.24), int(h * 0.28)), 0, 0, 360, 1, -1)
    bw = np.maximum(bw, ctrl_anchor)

    k_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
    bw = cv2.morphologyEx(bw, cv2.MORPH_CLOSE, k_close)
    k_open = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    bw = cv2.morphologyEx(bw, cv2.MORPH_OPEN, k_open)

    _, labels, stats, _ = cv2.connectedComponentsWithStats(bw, connectivity=8)
    anchor_labels = set(np.unique(labels[ctrl_anchor > 0])) - {0}
    palm_band = labels[int(h * 0.15) : int(h * 0.85), int(w * 0.15) : int(w * 0.55)]
    for lbl in np.unique(palm_band):
        if lbl > 0 and stats[lbl, cv2.CC_STAT_AREA] > (h * w * 0.03):
            anchor_labels.add(int(lbl))

    fg = np.isin(labels, list(anchor_labels)).astype(np.uint8)
    k_dil = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    fg = cv2.dilate(fg, k_dil, iterations=1)
    alpha = cv2.GaussianBlur(fg.astype(np.float32), (9, 9), 2.5)
    return np.clip(alpha, 0.0, 1.0)


def synthesize_random_bg_batch_torch(batch_size: int, h: int, w: int, device):
    """GPU-vectorized synthetic IR room background generator (gradients, stripes, glare, grain)."""
    import torch

    yy = torch.linspace(-1.0, 1.0, h, device=device).view(1, 1, h, 1)
    xx = torch.linspace(-1.0, 1.0, w, device=device).view(1, 1, 1, w)

    gx = torch.empty((batch_size, 1, 1, 1), device=device).uniform_(-0.45, 0.45)
    gy = torch.empty((batch_size, 1, 1, 1), device=device).uniform_(-0.45, 0.45)
    base = torch.empty((batch_size, 1, 1, 1), device=device).uniform_(0.02, 0.85)
    bg = base + gx * xx + gy * yy

    freq_x = torch.empty((batch_size, 1, 1, 1), device=device).uniform_(1.0, 12.0)
    freq_y = torch.empty((batch_size, 1, 1, 1), device=device).uniform_(1.0, 12.0)
    phase = torch.empty((batch_size, 1, 1, 1), device=device).uniform_(0.0, 6.28)
    amp = torch.empty((batch_size, 1, 1, 1), device=device).uniform_(0.0, 0.25)
    bg = bg + torch.sin(xx * freq_x + yy * freq_y + phase) * amp

    for _ in range(2):
        cx = torch.empty((batch_size, 1, 1, 1), device=device).uniform_(-1.0, 1.0)
        cy = torch.empty((batch_size, 1, 1, 1), device=device).uniform_(-1.0, 1.0)
        sx = torch.empty((batch_size, 1, 1, 1), device=device).uniform_(0.15, 0.65)
        sy = torch.empty((batch_size, 1, 1, 1), device=device).uniform_(0.15, 0.65)
        blob_w = torch.empty((batch_size, 1, 1, 1), device=device).uniform_(-0.35, 0.65)
        bg = bg + blob_w * torch.exp(-(((xx - cx) / sx) ** 2 + ((yy - cy) / sy) ** 2))

    noise_s = torch.empty((batch_size, 1, 1, 1), device=device).uniform_(0.01, 0.06)
    bg = bg + torch.randn((batch_size, 1, h, w), device=device) * noise_s
    return bg.clamp_(0.0, 1.0)


def gpu_augment_v5(x, fg_mask):
    """Full V5 GPU domain randomization: synthetic BG, mount reattach jitter, IR lighting, glare, noise."""
    import torch
    import torch.nn.functional as F

    b, seq_len, _, h, w = x.shape
    device = x.device

    # 1) Synthetic background replacement (65%)
    bg_prob = torch.rand((b, 1, 1, 1, 1), device=device) < 0.65
    if bg_prob.any():
        synth_bg = synthesize_random_bg_batch_torch(b, h, w, device).unsqueeze(1)
        blend_w = torch.empty((b, 1, 1, 1, 1), device=device).uniform_(0.65, 1.0)
        replaced = x * fg_mask + (synth_bg * blend_w + x * (1.0 - blend_w)) * (1.0 - fg_mask)
        x = torch.where(bg_prob, replaced, x)

    # 2) Mount-reattach affine jitter (+/-7 deg, +/-6% shift, 0.93..1.07 scale)
    if torch.rand(1).item() < 0.80:
        angle = (torch.rand(b, device=device) * 2.0 - 1.0) * (7.0 * math.pi / 180.0)
        scale = torch.empty(b, device=device).uniform_(0.93, 1.07)
        tx = torch.empty(b, device=device).uniform_(-0.06, 0.06)
        ty = torch.empty(b, device=device).uniform_(-0.06, 0.06)
        ca, sa = torch.cos(angle) / scale, torch.sin(angle) / scale
        theta = torch.zeros((b, 2, 3), device=device, dtype=x.dtype)
        theta[:, 0, 0] = ca
        theta[:, 0, 1] = -sa
        theta[:, 0, 2] = tx
        theta[:, 1, 0] = sa
        theta[:, 1, 1] = ca
        theta[:, 1, 2] = ty
        x_ch = x.squeeze(2)
        grid = F.affine_grid(theta, x_ch.size(), align_corners=False)
        x = F.grid_sample(x_ch, grid, mode="bilinear", padding_mode="border", align_corners=False).unsqueeze(2)

    # 3) IR brightness / contrast / gamma + subtle per-frame flicker
    alpha = torch.empty((b, 1, 1, 1, 1), device=device).uniform_(0.78, 1.22)
    beta = torch.empty((b, 1, 1, 1, 1), device=device).uniform_(-0.10, 0.10)
    gamma = torch.empty((b, 1, 1, 1, 1), device=device).uniform_(0.82, 1.22)
    flicker = torch.empty((b, seq_len, 1, 1, 1), device=device).uniform_(0.96, 1.04)
    x = (((x.clamp(1e-4, 1.0) ** gamma) * alpha + beta) * flicker).clamp(0.0, 1.0)

    # 4) Localized IR glare (22%)
    if torch.rand(1).item() < 0.22:
        yy = torch.linspace(0.0, 1.0, h, device=device).view(1, 1, 1, h, 1)
        xx = torch.linspace(0.0, 1.0, w, device=device).view(1, 1, 1, 1, w)
        cx = torch.empty((b, 1, 1, 1, 1), device=device).uniform_(0.15, 0.90)
        cy = torch.empty((b, 1, 1, 1, 1), device=device).uniform_(0.10, 0.90)
        rad = torch.empty((b, 1, 1, 1, 1), device=device).uniform_(0.12, 0.26)
        glare = torch.exp(-(((xx - cx) ** 2 + (yy - cy) ** 2) / (2.0 * rad * rad)))
        strength = torch.empty((b, 1, 1, 1, 1), device=device).uniform_(0.14, 0.38)
        b_mask = (torch.rand((b, 1, 1, 1, 1), device=device) < 0.45).float()
        x = (x + glare * strength * b_mask).clamp(0.0, 1.0)

    # 5) Sensor noise
    if torch.rand(1).item() < 0.55:
        sigma_n = torch.empty((b, 1, 1, 1, 1), device=device).uniform_(0.005, 0.025)
        x = (x + torch.randn_like(x) * sigma_n).clamp(0.0, 1.0)
    return x
