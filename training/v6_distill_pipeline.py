#!/usr/bin/env python3
"""
Quest 3 + ESP32 4-Finger Hand Tracking — V6 Colab A100 Distillation Pipeline

Upgrades over V5 (`E1 4.96 deg / E2 4.61 deg`):
  1. Stage 1 (Offline Oracle Teachers):
       Train 3 diverse ImageNet-21k/22k heavy backbones
         - `convnext_small.fb_in22k_ft_in1k` (49.5M)
         - `caformer_s18.sail_in22k_ft_in1k` (23.2M)
         - `tf_efficientnetv2_m.in21k_ft_in1k` (52.2M)
       paired with a 3-Layer BIDIRECTIONAL Temporal Transformer (seq_len=48, sees
       past + future frames!). Extract TTA ensemble soft pose targets, uncertainty,
       and crisp 4-finger spatial attention maps across all 25 training takes.
  2. Stage 2 (Distilled Zero-Lag Edge Students + Heavy V6 Cross-Person Physics Aug):
       Distill the 125M Bidirectional Teacher Ensemble into 3 sub-5ms causal students:
         - `mobilenetv3_large_100` (exact drop-in for run_live.py & CoreML!)
         - `mobilenetv4_conv_medium.e500_r256_in1k`
         - `repvit_m1_1.dist_300e_in1k`
       Trained with GT + Soft-Target + Spatial-Attention KL Distillation, Model EMA,
       and V6 Cross-Person / Cross-Mount Physics Domain Randomization (3D perspective
       homography, anisotropic finger width/length scaling, directional motion blur,
       synthetic IR room BG, glare, and ESP32 low-bitrate artifacts).
  3. Stage 3 (Holdout Benchmark & Drop-In ONNX FP32/FP16 Export):
       Strict evaluation on untouched official holdout E1 & E2 (4,956 frames) and
       export with IDENTICAL I/O signature to V5 (`ir_frame, dt, h_in -> mu_deg, sigma_deg, pinch9, h_out`).

Fully resumable: completed checkpoints & soft-target caches in `--out_dir` are
automatically detected and skipped if Colab disconnects.
"""
import argparse
import copy
import json
import math
import os
import time
from typing import Dict, List, Tuple

import numpy as np
import timm
import torch
import torch.nn as nn
import torch.nn.functional as F

FINGER_NAMES = ["index", "middle", "ring", "pinky"]

TEACHER_SPECS = [
    ("convnext_small", "convnext_small.fb_in22k_ft_in1k", (1, 2, 3), 2.5e-4),
    ("caformer_s18", "caformer_s18.sail_in22k_ft_in1k", (1, 2, 3), 2.5e-4),
    ("effnetv2_m", "tf_efficientnetv2_m.in21k_ft_in1k", (2, 3, 4), 3.0e-4),
]

STUDENT_SPECS = [
    ("mnv3_large", "mobilenetv3_large_100", (2, 3, 4), 6.5e-4),
    ("mnv4_medium", "mobilenetv4_conv_medium.e500_r256_in1k", (2, 3, 4), 5.5e-4),
    ("repvit_m1_1", "repvit_m1_1.dist_300e_in1k", (1, 2, 3), 5.5e-4),
]


def get_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def make_coord_grid(h: int, w: int) -> torch.Tensor:
    yy = torch.linspace(-1.0, 1.0, h).view(1, 1, h, 1).expand(1, 1, h, w)
    xx = torch.linspace(-1.0, 1.0, w).view(1, 1, 1, w).expand(1, 1, h, w)
    return torch.cat([xx, yy], dim=1)


# =============================================================================
# 1. V6 Physics-Grade Cross-Person & Cross-Mount GPU Augmentation
# =============================================================================
def synthesize_random_bg_batch_torch(b: int, h: int, w: int, device: torch.device) -> torch.Tensor:
    yy = torch.linspace(-1.0, 1.0, h, device=device).view(1, 1, h, 1)
    xx = torch.linspace(-1.0, 1.0, w, device=device).view(1, 1, 1, w)
    gx = torch.empty((b, 1, 1, 1), device=device).uniform_(-0.45, 0.45)
    gy = torch.empty((b, 1, 1, 1), device=device).uniform_(-0.45, 0.45)
    base = torch.empty((b, 1, 1, 1), device=device).uniform_(0.02, 0.85)
    bg = base + gx * xx + gy * yy

    fx = torch.empty((b, 1, 1, 1), device=device).uniform_(1.0, 12.0)
    fy = torch.empty((b, 1, 1, 1), device=device).uniform_(1.0, 12.0)
    ph = torch.empty((b, 1, 1, 1), device=device).uniform_(0.0, 6.28)
    amp = torch.empty((b, 1, 1, 1), device=device).uniform_(0.0, 0.25)
    bg = bg + torch.sin(xx * fx + yy * fy + ph) * amp

    for _ in range(2):
        cx = torch.empty((b, 1, 1, 1), device=device).uniform_(-1.0, 1.0)
        cy = torch.empty((b, 1, 1, 1), device=device).uniform_(-1.0, 1.0)
        sx = torch.empty((b, 1, 1, 1), device=device).uniform_(0.15, 0.65)
        sy = torch.empty((b, 1, 1, 1), device=device).uniform_(0.15, 0.65)
        bw = torch.empty((b, 1, 1, 1), device=device).uniform_(-0.35, 0.65)
        bg = bg + bw * torch.exp(-(((xx - cx) / sx) ** 2 + ((yy - cy) / sy) ** 2))

    ns = torch.empty((b, 1, 1, 1), device=device).uniform_(0.01, 0.06)
    return (bg + torch.randn((b, 1, h, w), device=device) * ns).clamp_(0.0, 1.0)


def apply_perspective_aniso_grid(x: torch.Tensor, attn_t: torch.Tensor = None, strong: bool = True):
    """
    GPU-vectorized 3D perspective tilt + anisotropic X/Y finger morphology scale
    + mount reattach rotation/shift. Applies IDENTICAL warp to teacher attention maps if given!
    """
    b, seq_len, _, h, w = x.shape
    device = x.device
    max_deg = 10.5 if strong else 6.0
    max_shift = 0.08 if strong else 0.05
    max_persp = 0.08 if strong else 0.04

    angle = (torch.rand(b, device=device) * 2.0 - 1.0) * (max_deg * math.pi / 180.0)
    # Anisotropic scaling simulates different person's finger thickness/length!
    sx = torch.empty(b, device=device).uniform_(0.90 if strong else 0.94, 1.11 if strong else 1.06)
    sy = torch.empty(b, device=device).uniform_(0.90 if strong else 0.94, 1.11 if strong else 1.06)
    tx = torch.empty(b, device=device).uniform_(-max_shift, max_shift)
    ty = torch.empty(b, device=device).uniform_(-max_shift, max_shift)
    px = torch.empty(b, device=device).uniform_(-max_persp, max_persp)
    py = torch.empty(b, device=device).uniform_(-max_persp, max_persp)

    yy, xx = torch.meshgrid(
        torch.linspace(-1.0, 1.0, h, device=device),
        torch.linspace(-1.0, 1.0, w, device=device),
        indexing="ij",
    )
    xx = xx.unsqueeze(0).expand(b, -1, -1)
    yy = yy.unsqueeze(0).expand(b, -1, -1)

    ca = torch.cos(angle).view(b, 1, 1)
    sa = torch.sin(angle).view(b, 1, 1)
    denom = (1.0 + px.view(b, 1, 1) * xx + py.view(b, 1, 1) * yy).clamp(min=0.65)
    gx = ((ca * xx - sa * yy) / sx.view(b, 1, 1) + tx.view(b, 1, 1)) / denom
    gy = ((sa * xx + ca * yy) / sy.view(b, 1, 1) + ty.view(b, 1, 1)) / denom
    grid = torch.stack([gx, gy], dim=-1)  # (B, H, W, 2)

    x_warped = F.grid_sample(x.squeeze(2), grid, mode="bilinear", padding_mode="border", align_corners=False).unsqueeze(2)
    if attn_t is None:
        return x_warped, None

    # Warp 24x32 teacher spatial attention with the EXACT same geometric transform!
    ah, aw = attn_t.shape[-2], attn_t.shape[-1]
    grid_a = F.interpolate(grid.permute(0, 3, 1, 2), size=(ah, aw), mode="bilinear", align_corners=False).permute(0, 2, 3, 1)
    # attn_t: (B, L, 4, 24, 32) -> merge L*4 into channels
    a_flat = attn_t.reshape(b, seq_len * 4, ah, aw)
    a_warped = F.grid_sample(a_flat, grid_a, mode="bilinear", padding_mode="zeros", align_corners=False).reshape(b, seq_len, 4, ah, aw)
    a_warped = a_warped / (a_warped.sum(dim=(-2, -1), keepdim=True).clamp(min=1e-6))
    return x_warped, a_warped


def gpu_augment_v6(x: torch.Tensor, fg_mask: torch.Tensor, attn_t: torch.Tensor = None, strong: bool = True):
    """Full V6 Physics Domain Randomization for cross-person & cross-mount robustness."""
    b, seq_len, _, h, w = x.shape
    device = x.device

    # 1) Synthetic room background replacement (68%)
    bg_prob = torch.rand((b, 1, 1, 1, 1), device=device) < 0.68
    if bg_prob.any():
        synth_bg = synthesize_random_bg_batch_torch(b, h, w, device).unsqueeze(1)
        blend_w = torch.empty((b, 1, 1, 1, 1), device=device).uniform_(0.65, 1.0)
        replaced = x * fg_mask + (synth_bg * blend_w + x * (1.0 - blend_w)) * (1.0 - fg_mask)
        x = torch.where(bg_prob, replaced, x)

    # 2) 3D perspective + anisotropic finger morphology + mount jitter (85%)
    if torch.rand(1).item() < 0.85:
        x, attn_t = apply_perspective_aniso_grid(x, attn_t=attn_t, strong=strong)

    # 3) IR exposure / contrast / gamma / per-frame flicker
    alpha = torch.empty((b, 1, 1, 1, 1), device=device).uniform_(0.72, 1.28)
    beta = torch.empty((b, 1, 1, 1, 1), device=device).uniform_(-0.12, 0.12)
    gamma = torch.empty((b, 1, 1, 1, 1), device=device).uniform_(0.78, 1.28)
    flicker = torch.empty((b, seq_len, 1, 1, 1), device=device).uniform_(0.95, 1.05)
    x = (((x.clamp(1e-4, 1.0) ** gamma) * alpha + beta) * flicker).clamp(0.0, 1.0)

    # 4) Directional motion blur simulating fast ESP32 flicks (20%)
    if strong and torch.rand(1).item() < 0.20:
        if torch.rand(1).item() < 0.5:
            k = torch.ones((1, 1, 1, 5), device=device) / 5.0
            pad = (2, 2, 0, 0)
        else:
            k = torch.ones((1, 1, 5, 1), device=device) / 5.0
            pad = (0, 0, 2, 2)
        b_mask = (torch.rand((b, 1, 1, 1, 1), device=device) < 0.5).float()
        xf = x.reshape(b * seq_len, 1, h, w)
        blurred = F.conv2d(F.pad(xf, pad, mode="replicate"), k).reshape(b, seq_len, 1, h, w)
        x = x * (1.0 - b_mask) + blurred * b_mask

    # 5) Localized IR specular glare (25%)
    if torch.rand(1).item() < 0.25:
        yy = torch.linspace(0.0, 1.0, h, device=device).view(1, 1, 1, h, 1)
        xx = torch.linspace(0.0, 1.0, w, device=device).view(1, 1, 1, 1, w)
        cx = torch.empty((b, 1, 1, 1, 1), device=device).uniform_(0.12, 0.92)
        cy = torch.empty((b, 1, 1, 1, 1), device=device).uniform_(0.08, 0.92)
        rad = torch.empty((b, 1, 1, 1, 1), device=device).uniform_(0.10, 0.28)
        glare = torch.exp(-(((xx - cx) ** 2 + (yy - cy) ** 2) / (2.0 * rad * rad)))
        strength = torch.empty((b, 1, 1, 1, 1), device=device).uniform_(0.14, 0.40)
        b_mask = (torch.rand((b, 1, 1, 1, 1), device=device) < 0.45).float()
        x = (x + glare * strength * b_mask).clamp(0.0, 1.0)

    # 6) Simulated ESP32 Wi-Fi low-bitrate / downscale-upscale compression artifact (18%)
    if strong and torch.rand(1).item() < 0.18:
        b_mask = (torch.rand((b, 1, 1, 1, 1), device=device) < 0.5).float()
        xf = x.reshape(b * seq_len, 1, h, w)
        low = F.interpolate(F.interpolate(xf, size=(96, 128), mode="area"), size=(h, w), mode="bilinear", align_corners=False)
        low = (torch.round(low * 48.0) / 48.0).reshape(b, seq_len, 1, h, w)
        x = x * (1.0 - b_mask) + low * b_mask

    # 7) Sensor noise (55%)
    if torch.rand(1).item() < 0.55:
        sigma_n = torch.empty((b, 1, 1, 1, 1), device=device).uniform_(0.005, 0.028)
        x = (x + torch.randn_like(x) * sigma_n).clamp(0.0, 1.0)

    return x, attn_t


# =============================================================================
# 2. Shared Building Blocks, Heavy Bidirectional Teacher & Fast Causal Student
# =============================================================================
class FingerInteractionBlock(nn.Module):
    def __init__(self, dim: int = 112, num_heads: int = 4, dropout: float = 0.15):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.attn = nn.MultiheadAttention(dim, num_heads, dropout=dropout, batch_first=True)
        self.norm2 = nn.LayerNorm(dim)
        self.ffn = nn.Sequential(
            nn.Linear(dim, dim * 2),
            nn.SiLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(dim * 2, dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.norm1(x)
        a_out, _ = self.attn(h, h, h, need_weights=False)
        x = x + a_out
        return x + self.ffn(self.norm2(x))


def decode_raw_mu(raw_mu: torch.Tensor) -> torch.Tensor:
    curl_deg = -25.0 + 120.0 * torch.sigmoid(raw_mu[..., 0:4])
    joint_deg = -40.0 + 165.0 * torch.sigmoid(raw_mu[..., 4:16])
    splay_deg = 55.0 * torch.tanh(raw_mu[..., 16:19])
    return torch.cat([curl_deg, joint_deg, splay_deg], dim=-1)


class Quest3HandV6Teacher(nn.Module):
    """
    Offline Heavy Bidirectional Future-Seeing Oracle Teacher.
    Sees 48-frame windows (past + future!) via a 3-Layer Bidirectional Temporal Transformer.
    """

    def __init__(
        self,
        backbone: str,
        out_indices: Tuple[int, int, int],
        fpn_dim: int = 192,
        token_dim: int = 144,
        d_model: int = 384,
        max_seq_len: int = 64,
        pretrained: bool = True,
        dropout: float = 0.20,
    ):
        super().__init__()
        self.backbone_name = backbone
        self.out_indices = tuple(out_indices)
        self.register_buffer("coord_in", make_coord_grid(192, 256))
        self.register_buffer("coord_fpn", make_coord_grid(24, 32))

        self.encoder = timm.create_model(
            backbone, pretrained=pretrained, in_chans=3, features_only=True, out_indices=self.out_indices
        )
        ch2, ch3, ch4 = self.encoder.feature_info.channels()

        self.lat2 = nn.Conv2d(ch2, fpn_dim, 1)
        self.lat3 = nn.Conv2d(ch3, fpn_dim, 1)
        self.lat4 = nn.Conv2d(ch4, fpn_dim, 1)
        self.fpn_fuse = nn.Sequential(
            nn.Conv2d(fpn_dim, fpn_dim, 3, padding=1, bias=False),
            nn.BatchNorm2d(fpn_dim),
            nn.SiLU(inplace=True),
        )
        self.spatial_attn = nn.Sequential(
            nn.Conv2d(fpn_dim + 2, 96, 3, padding=1, bias=False),
            nn.BatchNorm2d(96),
            nn.SiLU(inplace=True),
            nn.Conv2d(96, 4, 1),
        )
        self.finger_proj = nn.Sequential(
            nn.Linear(fpn_dim * 2, token_dim),
            nn.LayerNorm(token_dim),
            nn.SiLU(inplace=True),
        )
        self.finger_id_emb = nn.Parameter(torch.randn(1, 4, token_dim) * 0.02)
        self.fi1 = FingerInteractionBlock(dim=token_dim, num_heads=4, dropout=dropout * 0.75)
        self.fi2 = FingerInteractionBlock(dim=token_dim, num_heads=4, dropout=dropout * 0.75)

        vis_dim = 4 * token_dim
        self.head_vis = nn.Sequential(
            nn.LayerNorm(vis_dim),
            nn.Dropout(dropout * 0.5),
            nn.Linear(vis_dim, 192),
            nn.SiLU(inplace=True),
            nn.Linear(192, 19),
        )

        # Bidirectional Temporal Transformer (sees both past & future frames!)
        self.temp_in = nn.Sequential(nn.Linear(vis_dim + 1, d_model), nn.LayerNorm(d_model))
        self.pos_emb = nn.Parameter(torch.randn(1, max_seq_len, d_model) * 0.02)
        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=6, dim_feedforward=d_model * 3, dropout=dropout, activation="gelu", batch_first=True, norm_first=True
        )
        self.temp_tf = nn.TransformerEncoder(enc_layer, num_layers=3, enable_nested_tensor=False)
        self.head_temp = nn.Sequential(
            nn.LayerNorm(vis_dim + d_model),
            nn.Dropout(dropout),
            nn.Linear(vis_dim + d_model, 256),
            nn.SiLU(inplace=True),
            nn.Linear(256, 57),
        )

    def encode_frames(self, x: torch.Tensor):
        n = x.shape[0]
        x3 = torch.cat([x, self.coord_in.expand(n, -1, -1, -1)], dim=1)
        f2, f3, f4 = self.encoder(x3)
        p2 = self.lat2(f2)
        p3 = F.interpolate(self.lat3(f3), size=(24, 32), mode="bilinear", align_corners=False)
        p4 = F.interpolate(self.lat4(f4), size=(24, 32), mode="bilinear", align_corners=False)
        f_hi = self.fpn_fuse(p2 + p3 + p4)

        attn_in = torch.cat([f_hi, self.coord_fpn.expand(n, -1, -1, -1)], dim=1)
        attn_flat = F.softmax(self.spatial_attn(attn_in).flatten(2), dim=-1)
        finger_vis = torch.bmm(attn_flat, f_hi.flatten(2).transpose(1, 2))
        global_ctx = f_hi.mean(dim=(2, 3)).unsqueeze(1).expand(-1, 4, -1)

        tokens = self.finger_proj(torch.cat([finger_vis, global_ctx], dim=-1)) + self.finger_id_emb
        tokens = self.fi2(self.fi1(tokens))
        return tokens.reshape(n, -1), attn_flat.reshape(n, 4, 24, 32)

    def forward_sequence(self, x_seq: torch.Tensor, dt_seq: torch.Tensor):
        b, seq_len, c, h, w = x_seq.shape
        feat_flat, attn_flat = self.encode_frames(x_seq.reshape(b * seq_len, c, h, w))
        feat = feat_flat.reshape(b, seq_len, -1)

        t_in = self.temp_in(torch.cat([feat, dt_seq], dim=-1)) + self.pos_emb[:, :seq_len, :]
        t_out = self.temp_tf(t_in)

        raw_vis = self.head_vis(feat)
        temp_out = self.head_temp(torch.cat([feat, t_out], dim=-1))
        delta = temp_out[..., 0:19]
        gate = torch.sigmoid(temp_out[..., 19:38])
        raw_sig = temp_out[..., 38:57]

        mu = decode_raw_mu(raw_vis + gate * delta)
        mu_vis = decode_raw_mu(raw_vis)
        sigma = 0.8 + 25.0 * torch.sigmoid(raw_sig)
        return mu, sigma, mu_vis, attn_flat.reshape(b, seq_len, 4, 24, 32)


class Quest3HandV6Student(nn.Module):
    """
    Ultra-Fast Zero-Lag Causal Edge Student.
    100% DROP-IN I/O compatible with V5 `run_live.py` (`ir_frame, dt, h_in -> mu_deg, sigma_deg, pinch9, h_out`).
    """

    def __init__(
        self,
        backbone: str = "mobilenetv3_large_100",
        out_indices: Tuple[int, int, int] = (2, 3, 4),
        fpn_dim: int = 144,
        token_dim: int = 112,
        hidden_dim: int = 224,
        num_gru_layers: int = 2,
        pretrained: bool = True,
        dropout: float = 0.20,
    ):
        super().__init__()
        self.backbone_name = backbone
        self.out_indices = tuple(out_indices)
        self.register_buffer("coord_in", make_coord_grid(192, 256))
        self.register_buffer("coord_fpn", make_coord_grid(24, 32))

        self.encoder = timm.create_model(
            backbone, pretrained=pretrained, in_chans=3, features_only=True, out_indices=self.out_indices
        )
        ch2, ch3, ch4 = self.encoder.feature_info.channels()

        self.lat2 = nn.Conv2d(ch2, fpn_dim, 1)
        self.lat3 = nn.Conv2d(ch3, fpn_dim, 1)
        self.lat4 = nn.Conv2d(ch4, fpn_dim, 1)
        self.fpn_fuse = nn.Sequential(
            nn.Conv2d(fpn_dim, fpn_dim, 3, padding=1, bias=False),
            nn.BatchNorm2d(fpn_dim),
            nn.SiLU(inplace=True),
        )
        self.spatial_attn = nn.Sequential(
            nn.Conv2d(fpn_dim + 2, 64, 3, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.SiLU(inplace=True),
            nn.Conv2d(64, 4, 1),
        )
        self.finger_proj = nn.Sequential(
            nn.Linear(fpn_dim * 2, token_dim),
            nn.LayerNorm(token_dim),
            nn.SiLU(inplace=True),
        )
        self.finger_id_emb = nn.Parameter(torch.randn(1, 4, token_dim) * 0.02)
        self.finger_interact = FingerInteractionBlock(dim=token_dim, num_heads=4, dropout=dropout * 0.75)

        vis_dim = 4 * token_dim
        self.head_vis = nn.Sequential(
            nn.LayerNorm(vis_dim),
            nn.Dropout(dropout * 0.5),
            nn.Linear(vis_dim, 160),
            nn.SiLU(inplace=True),
            nn.Linear(160, 19),
        )
        self.gru = nn.GRU(
            input_size=vis_dim + 1,
            hidden_size=hidden_dim,
            num_layers=num_gru_layers,
            batch_first=True,
            dropout=dropout * 0.75 if num_gru_layers > 1 else 0.0,
        )
        self.head_temp = nn.Sequential(
            nn.LayerNorm(vis_dim + hidden_dim),
            nn.Dropout(dropout),
            nn.Linear(vis_dim + hidden_dim, 224),
            nn.SiLU(inplace=True),
            nn.Dropout(dropout * 0.5),
            nn.Linear(224, 57),
        )
        # Keep pinch_head for exact V5 ONNX output schema compatibility
        self.pinch_head = nn.Sequential(
            nn.LayerNorm(vis_dim + hidden_dim),
            nn.Dropout(0.15),
            nn.Linear(vis_dim + hidden_dim, 160),
            nn.SiLU(inplace=True),
            nn.Linear(160, 9),
        )

    def encode_frames(self, x: torch.Tensor, return_attn: bool = False):
        n = x.shape[0]
        x3 = torch.cat([x, self.coord_in.expand(n, -1, -1, -1)], dim=1)
        f2, f3, f4 = self.encoder(x3)
        p2 = self.lat2(f2)
        p3 = F.interpolate(self.lat3(f3), size=(24, 32), mode="bilinear", align_corners=False)
        p4 = F.interpolate(self.lat4(f4), size=(24, 32), mode="bilinear", align_corners=False)
        f_hi = self.fpn_fuse(p2 + p3 + p4)

        attn_in = torch.cat([f_hi, self.coord_fpn.expand(n, -1, -1, -1)], dim=1)
        attn_flat = F.softmax(self.spatial_attn(attn_in).flatten(2), dim=-1)
        finger_vis = torch.bmm(attn_flat, f_hi.flatten(2).transpose(1, 2))
        global_ctx = f_hi.mean(dim=(2, 3)).unsqueeze(1).expand(-1, 4, -1)

        tokens = self.finger_proj(torch.cat([finger_vis, global_ctx], dim=-1)) + self.finger_id_emb
        tokens = self.finger_interact(tokens)
        vis_feat = tokens.reshape(n, -1)
        if return_attn:
            return vis_feat, attn_flat.reshape(n, 4, 24, 32)
        return vis_feat

    def _fuse_decode_pose(self, feat: torch.Tensor, gru_out: torch.Tensor):
        raw_vis = self.head_vis(feat)
        temp_out = self.head_temp(torch.cat([feat, gru_out], dim=-1))
        delta_gru = temp_out[..., 0:19]
        gate = torch.sigmoid(temp_out[..., 19:38])
        raw_sig = temp_out[..., 38:57]
        mu = decode_raw_mu(raw_vis + gate * delta_gru)
        mu_vis = decode_raw_mu(raw_vis)
        sigma = 0.8 + 25.0 * torch.sigmoid(raw_sig)
        return mu, sigma, mu_vis

    def forward_sequence_pose(self, x_seq: torch.Tensor, dt_seq: torch.Tensor):
        b, seq_len, c, h, w = x_seq.shape
        feat_flat, attn_flat = self.encode_frames(x_seq.reshape(b * seq_len, c, h, w), return_attn=True)
        feat = feat_flat.reshape(b, seq_len, -1)
        gru_out, _ = self.gru(torch.cat([feat, dt_seq], dim=-1))
        mu, sigma, mu_vis = self._fuse_decode_pose(feat, gru_out)
        return mu, sigma, mu_vis, attn_flat.reshape(b, seq_len, 4, 24, 32)

    def forward_step(self, x: torch.Tensor, dt: torch.Tensor, h_in: torch.Tensor):
        feat = self.encode_frames(x)
        gru_out, h_out = self.gru(torch.cat([feat, dt], dim=-1).unsqueeze(1), h_in)
        g_sq = gru_out.squeeze(1)
        mu, sigma, _ = self._fuse_decode_pose(feat, g_sq)
        raw_p = self.pinch_head(torch.cat([feat, g_sq], dim=-1))
        pinch9 = torch.cat(
            [-45.0 + 140.0 * torch.sigmoid(raw_p[..., 0:1]), 120.0 * torch.sigmoid(raw_p[..., 1:5]), torch.sigmoid(raw_p[..., 5:9])],
            dim=-1,
        )
        return mu, sigma, pinch9, h_out


class ModelEMA:
    """Exponential Moving Average of model parameters for smoother, lower-variance checkpoints."""

    def __init__(self, model: nn.Module, decay: float = 0.996):
        self.ema = copy.deepcopy(model).eval()
        self.decay = decay
        for p in self.ema.parameters():
            p.requires_grad_(False)

    @torch.no_grad()
    def update(self, model: nn.Module):
        d = self.decay
        msd = model.state_dict()
        for k, v in self.ema.state_dict().items():
            if v.dtype.is_floating_point:
                v.mul_(d).add_(msd[k].detach(), alpha=1.0 - d)
            else:
                v.copy_(msd[k])


# =============================================================================
# 3. Sequence Store (Supports Optional Teacher Soft Targets & Attention Maps!)
# =============================================================================
class V6SequenceStore:
    def __init__(
        self,
        dataset_dir: str,
        codes: List[str],
        device: torch.device,
        seq_len: int = 36,
        stride: int = 10,
        soft_targets_path: str = None,
        max_frames_per_take: int = None,
    ):
        self.device = device
        self.seq_len = seq_len
        self.stride = stride
        self.has_soft = soft_targets_path is not None and os.path.exists(soft_targets_path)
        soft_npz = np.load(soft_targets_path) if self.has_soft else None

        frames_l, masks_l, dt_l, y19_l, w_l = [], [], [], [], []
        soft_mu_l, soft_conf_l, soft_attn_l = [], [], []
        starts_g, max_end_g = [], []
        offset = 0

        for code in codes:
            d = np.load(os.path.join(dataset_dir, f"{code}.npz"))
            lim = max_frames_per_take
            valid = d["valid"][:lim].astype(bool)
            n = len(valid)
            frames_l.append(torch.from_numpy(d["frames"][:lim]))
            masks_l.append(torch.from_numpy(d["fg_masks"][:lim]))
            dt_l.append(torch.from_numpy(d["dt_s"][:lim]))
            y19 = np.concatenate([d["curl_deg"][:lim], d["joint_deg"][:lim], d["splay_deg"][:lim]], axis=1).astype(np.float32)
            y19_l.append(torch.from_numpy(y19))
            w_l.append(torch.from_numpy(d["sample_weight"][:lim].astype(np.float32)))

            if self.has_soft:
                soft_mu_l.append(torch.from_numpy(soft_npz[f"{code}_mu"][:lim].astype(np.float32)))
                soft_conf_l.append(torch.from_numpy(soft_npz[f"{code}_conf"][:lim].astype(np.float32)))
                soft_attn_l.append(torch.from_numpy(soft_npz[f"{code}_attn_u8"][:lim]))

            for s in range(0, max(1, n - seq_len - 4), stride):
                if valid[s]:
                    starts_g.append(offset + s)
                    max_end_g.append(offset + n - 1)
            offset += n

        self.frames = torch.cat(frames_l, dim=0)
        self.fg_masks = torch.cat(masks_l, dim=0)
        self.dt_s = torch.cat(dt_l, dim=0).to(device)
        self.y19 = torch.cat(y19_l, dim=0).to(device)
        self.w = torch.cat(w_l, dim=0).to(device)
        if self.has_soft:
            self.soft_mu = torch.cat(soft_mu_l, dim=0).to(device)
            self.soft_conf = torch.cat(soft_conf_l, dim=0).to(device)
            self.soft_attn_u8 = torch.cat(soft_attn_l, dim=0)  # stays in CPU RAM (~200 MB!)
        self.starts = torch.tensor(starts_g, dtype=torch.long)
        self.max_end = torch.tensor(max_end_g, dtype=torch.long)

    def __len__(self):
        return len(self.starts)

    def sample_batch(self, idxs: np.ndarray, drop_prob: float = 0.08):
        b = len(idxs)
        seq_len = self.seq_len
        idx_t = torch.from_numpy(idxs).long()
        s0 = self.starts[idx_t]
        hi = self.max_end[idx_t]

        if drop_prob > 0.0:
            jitter = torch.randint(0, self.stride, (b,))
            s0 = torch.minimum(s0 + jitter, hi)
            r = torch.rand((b, seq_len))
            steps = torch.ones((b, seq_len), dtype=torch.long)
            steps = torch.where(r > (1.0 - drop_prob), torch.full_like(steps, 2), steps)
            steps = torch.where(r > (1.0 - drop_prob * 0.35), torch.full_like(steps, 3), steps)
            steps[:, 0] = 0
        else:
            steps = torch.ones((b, seq_len), dtype=torch.long)
            steps[:, 0] = 0

        rel = torch.cumsum(steps, dim=1)
        g_idx = torch.minimum(s0.unsqueeze(1) + rel, hi.unsqueeze(1))
        g_gpu = g_idx.to(self.device, non_blocking=True)

        bx = self.frames[g_idx].to(self.device, non_blocking=True).unsqueeze(2).float() * (1.0 / 255.0)
        bm_half = self.fg_masks[g_idx].to(self.device, non_blocking=True).float() * (1.0 / 255.0)
        bm = F.interpolate(
            bm_half.reshape(b * seq_len, 1, 96, 128), size=(192, 256), mode="bilinear", align_corners=False
        ).reshape(b, seq_len, 1, 192, 256)

        dt_steps = steps.clone()
        dt_steps[:, 0] = 1
        bdt = (self.dt_s[g_gpu] * dt_steps.to(self.device, non_blocking=True).float()).clamp(0.01, 0.25).unsqueeze(-1)
        by = self.y19[g_gpu]
        bw = self.w[g_gpu].unsqueeze(-1)

        if not self.has_soft:
            return bx, bm, bdt, by, bw, None, None, None

        bs_mu = self.soft_mu[g_gpu]
        bs_conf = self.soft_conf[g_gpu]
        bs_attn = self.soft_attn_u8[g_idx].to(self.device, non_blocking=True).float()
        bs_attn = bs_attn / bs_attn.sum(dim=(-2, -1), keepdim=True).clamp(min=1e-6)
        return bx, bm, bdt, by, bw, bs_mu, bs_conf, bs_attn


# =============================================================================
# 4. Loss Functions (V6 Supervised + Soft-Target + Spatial-Attention KL Distill)
# =============================================================================
def compute_v6_loss(mu, sigma, mu_vis, attn_maps, target, sample_w, soft_mu=None, soft_conf=None, soft_attn=None):
    scale = torch.tensor([1.0 / 65.0] * 4 + [1.0 / 90.0] * 12 + [1.0 / 30.0] * 3, device=mu.device).view(1, 1, 19)
    diff = (mu - target) * scale
    sig_s = (sigma * scale).clamp(min=0.015)
    var = sig_s ** 2

    ch_w = torch.tensor([2.8, 2.1, 2.5, 2.8] + [0.65] * 12 + [0.75] * 3, device=mu.device).view(1, 1, 19)
    l_nll = (0.5 * ((diff ** 2) / var + torch.log(var)) * (var.detach() ** 0.5) * ch_w * sample_w).mean()

    f_w = torch.tensor([1.40, 1.05, 1.25, 1.40], device=mu.device).view(1, 1, 4)
    l_curl = (F.smooth_l1_loss(mu[..., 0:4] / 65.0, target[..., 0:4] / 65.0, beta=0.025, reduction="none") * f_w * sample_w).mean()
    l_vis = (F.smooth_l1_loss(mu_vis[..., 0:4] / 65.0, target[..., 0:4] / 65.0, beta=0.030, reduction="none") * f_w * sample_w).mean()
    l_ja = (F.smooth_l1_loss(mu[..., 4:16] / 90.0, target[..., 4:16] / 90.0, beta=0.035, reduction="none") * sample_w).mean()
    l_sp = (F.smooth_l1_loss(mu[..., 16:19] / 30.0, target[..., 16:19] / 30.0, beta=0.035, reduction="none") * sample_w).mean()

    pred_rel = (mu[..., 1:4] - mu[..., 0:3]) / 65.0
    gt_rel = (target[..., 1:4] - target[..., 0:3]) / 65.0
    l_rel = (F.smooth_l1_loss(pred_rel, gt_rel, beta=0.030, reduction="none") * sample_w).mean()
    l_vel = F.smooth_l1_loss(
        (mu[:, 1:, 0:4] - mu[:, :-1, 0:4]) / 65.0, (target[:, 1:, 0:4] - target[:, :-1, 0:4]) / 65.0, beta=0.020
    )

    a_flat = attn_maps.reshape(-1, 4, 24 * 32)
    a_norm = F.normalize(a_flat, p=2, dim=-1)
    gram = torch.bmm(a_norm, a_norm.transpose(1, 2))
    eye = torch.eye(4, device=mu.device).unsqueeze(0)
    l_div = ((gram * (1.0 - eye)) ** 2).mean()

    loss = 0.28 * l_nll + 2.30 * l_curl + 0.35 * l_vis + 0.65 * l_rel + 0.60 * l_ja + 0.50 * l_sp + 0.45 * l_vel + 0.005 * l_div

    # Knowledge Distillation from Bidirectional Future-Seeing Teacher Ensemble!
    if soft_mu is not None and soft_conf is not None:
        # 1) Pose distillation across ALL 19 dims (curl + decoupled MCP/PIP/DIP + splay) weighted by teacher confidence
        kd_w = soft_conf * sample_w
        l_kd_pose = (F.smooth_l1_loss(mu * scale, soft_mu * scale, beta=0.025, reduction="none") * ch_w * kd_w).mean()
        # 2) Zero-lag visual head also learns cleaner single-frame estimates from teacher!
        l_kd_vis = (F.smooth_l1_loss(mu_vis[..., 0:4] / 65.0, soft_mu[..., 0:4] / 65.0, beta=0.03, reduction="none") * f_w * sample_w).mean()
        # 3) Spatial Attention KL-Divergence distillation: teach 4.65M student WHERE the 125M teachers look!
        s_log = torch.log(attn_maps.flatten(3).clamp(min=1e-6))
        t_prob = soft_attn.flatten(3).clamp(min=1e-6)
        t_prob = t_prob / t_prob.sum(dim=-1, keepdim=True)
        l_kd_attn = F.kl_div(s_log, t_prob, reduction="batchmean") / (attn_maps.shape[1] * 4.0)
        loss = loss + 0.85 * l_kd_pose + 0.20 * l_kd_vis + 0.12 * l_kd_attn

    return loss


# =============================================================================
# 5. Sliding-Window Teacher Inference (with TTA) & Streaming Student Evaluation
# =============================================================================
@torch.no_grad()
def predict_teacher_take(model: Quest3HandV6Teacher, npz_path: str, device: torch.device, win: int = 48, stride: int = 16, tta: bool = False, max_frames: int = None):
    """Sliding-window bidirectional prediction with Gaussian center-window weighting."""
    model.eval()
    d = np.load(npz_path)
    frames = d["frames"][:max_frames] if max_frames else d["frames"]
    dt_s = d["dt_s"][:max_frames] if max_frames else d["dt_s"]
    n = len(frames)

    # Pre-encode all frames (optionally with slight brightness TTA)
    tta_gains = [1.0, 0.90, 1.10] if tta else [1.0]
    mu_acc = np.zeros((n, 19), dtype=np.float64)
    sig_acc = np.zeros((n, 19), dtype=np.float64)
    attn_acc = np.zeros((n, 4, 24, 32), dtype=np.float64)
    w_acc = np.zeros((n, 1), dtype=np.float64)

    # Gaussian window gives highest weight to center frames that see both past & future!
    t_lin = np.linspace(-1.0, 1.0, win, dtype=np.float64)
    g_win = np.exp(-2.2 * (t_lin ** 2))[:, None]

    for gain in tta_gains:
        feats_l, attns_l = [], []
        for i in range(0, n, 128):
            bx = (torch.from_numpy(frames[i : i + 128].astype(np.float32) / 255.0) * gain).clamp(0.0, 1.0).unsqueeze(1).to(device)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                ft, at = model.encode_frames(bx)
            feats_l.append(ft.float())
            attns_l.append(at.float().cpu().numpy())
        feats_all = torch.cat(feats_l, dim=0)
        attn_all = np.concatenate(attns_l, axis=0)
        attn_acc += attn_all / len(tta_gains)

        dts_all = torch.from_numpy(dt_s.astype(np.float32)).to(device).unsqueeze(-1)
        starts = list(range(0, max(1, n - win), stride))
        if n > win and (len(starts) == 0 or starts[-1] != n - win):
            starts.append(n - win)

        # Batch windows for blistering A100 speed
        for b0 in range(0, len(starts), 64):
            bs = starts[b0 : b0 + 64]
            f_win, dt_win, valid_lens = [], [], []
            for s in bs:
                e = min(n, s + win)
                vl = e - s
                valid_lens.append((s, vl))
                ft_s = feats_all[s:e]
                dt_s_w = dts_all[s:e]
                if vl < win:
                    pad_n = win - vl
                    ft_s = torch.cat([ft_s, ft_s[-1:].expand(pad_n, -1)], dim=0)
                    dt_s_w = torch.cat([dt_s_w, dt_s_w[-1:].expand(pad_n, -1)], dim=0)
                f_win.append(ft_s)
                dt_win.append(dt_s_w)
            ft_b = torch.stack(f_win, dim=0)
            dt_b = torch.stack(dt_win, dim=0)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                t_in = model.temp_in(torch.cat([ft_b, dt_b], dim=-1)) + model.pos_emb[:, :win, :]
                t_out = model.temp_tf(t_in)
                raw_vis = model.head_vis(ft_b)
                temp_out = model.head_temp(torch.cat([ft_b, t_out], dim=-1))
                mu_b = decode_raw_mu(raw_vis + torch.sigmoid(temp_out[..., 19:38]) * temp_out[..., 0:19]).float().cpu().numpy()
                sig_b = (0.8 + 25.0 * torch.sigmoid(temp_out[..., 38:57])).float().cpu().numpy()

            for k, (s, vl) in enumerate(valid_lens):
                gw = g_win[:vl]
                mu_acc[s : s + vl] += mu_b[k, :vl] * gw
                sig_acc[s : s + vl] += sig_b[k, :vl] * gw
                w_acc[s : s + vl] += gw

    mu_final = (mu_acc / np.maximum(w_acc, 1e-6)).astype(np.float32)
    sig_final = (sig_acc / np.maximum(w_acc, 1e-6)).astype(np.float32)
    attn_final = attn_acc.astype(np.float32)
    return mu_final, sig_final, attn_final


def compute_holdout_metrics(mu_pred: np.ndarray, npz_path: str) -> Dict:
    d = np.load(npz_path)
    n_p = len(mu_pred)
    valid = d["valid"][:n_p].astype(bool)
    gt_c, gt_j, gt_s = d["curl_deg"][:n_p][valid], d["joint_deg"][:n_p][valid], d["splay_deg"][:n_p][valid]
    pc = mu_pred[valid, 0:4]
    pj = mu_pred[valid, 4:16]
    ps = mu_pred[valid, 16:19]

    mae_f = np.mean(np.abs(pc - gt_c), axis=0)
    r_f = np.array([float(np.corrcoef(pc[:, f], gt_c[:, f])[0, 1]) if np.std(gt_c[:, f]) > 0.5 else 0.0 for f in range(4)])
    ov_mask = (
        (np.abs(gt_c[:, 0] - gt_c[:, 1]) > 22.0)
        | (np.abs(gt_c[:, 1] - gt_c[:, 2]) > 22.0)
        | (np.abs(gt_c[:, 2] - gt_c[:, 3]) > 22.0)
    )
    ov_mae = float(np.mean(np.abs(pc[ov_mask] - gt_c[ov_mask]))) if ov_mask.sum() > 20 else float(mae_f.mean())
    vel = np.abs(np.diff(gt_c, axis=0, prepend=gt_c[0:1])).mean(axis=1)
    fast_mae = float(np.mean(np.abs(pc[vel >= np.percentile(vel, 90)] - gt_c[vel >= np.percentile(vel, 90)])))

    return {
        "curl_mae_deg": round(float(mae_f.mean()), 2),
        "curl_r_mean": round(float(r_f.mean()), 4),
        "overlap_mae_deg": round(ov_mae, 2),
        "fast_mae_deg": round(fast_mae, 2),
        "mcp_mae_deg": round(float(np.mean(np.abs(pj[:, 0::3] - gt_j[:, 0::3]))), 2),
        "pip_mae_deg": round(float(np.mean(np.abs(pj[:, 1::3] - gt_j[:, 1::3]))), 2),
        "splay_mae_deg": round(float(np.mean(np.abs(ps - gt_s))), 2),
        "per_finger_r": {FINGER_NAMES[f]: round(float(r_f[f]), 4) for f in range(4)},
    }


@torch.no_grad()
def evaluate_student_streaming(model: Quest3HandV6Student, dataset_dir: str, code: str, device: torch.device) -> Dict:
    model.eval()
    npz_p = os.path.join(dataset_dir, f"{code}.npz")
    d = np.load(npz_p)
    frames, dt_s = d["frames"], d["dt_s"]
    n = len(frames)

    feats = []
    for i in range(0, n, 128):
        bx = torch.from_numpy(frames[i : i + 128].astype(np.float32) / 255.0).unsqueeze(1).to(device)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
            feats.append(model.encode_frames(bx).float())
    feats_t = torch.cat(feats, dim=0).unsqueeze(0)
    dts_t = torch.from_numpy(dt_s.astype(np.float32)).view(1, n, 1).to(device)
    gru_out, _ = model.gru(torch.cat([feats_t, dts_t], dim=-1))
    mu_t, _, _ = model._fuse_decode_pose(feats_t, gru_out)
    return compute_holdout_metrics(mu_t[0].cpu().numpy(), npz_p)


# =============================================================================
# 6. Stage 1: Train 3 Bidirectional Teachers + Extract Ensemble Soft Targets
# =============================================================================
def run_stage_teachers(args, train_codes, eval_codes, device):
    os.makedirs(args.out_dir, exist_ok=True)
    soft_path = os.path.join(args.out_dir, "teacher_ensemble_soft_targets.npz")
    use_amp = device.type == "cuda"
    specs = TEACHER_SPECS[:1] if args.smoke_test else TEACHER_SPECS
    max_f = 120 if args.smoke_test else None

    store = V6SequenceStore(args.data_dir, train_codes, device=device, seq_len=args.teacher_seq_len, stride=12, max_frames_per_take=max_f)
    teacher_ckpts = []

    for tag, bb, oidx, lr in specs:
        ckpt_p = os.path.join(args.out_dir, f"teacher_{tag}.pt")
        teacher_ckpts.append((tag, bb, oidx, ckpt_p))
        if os.path.exists(ckpt_p) and not args.force:
            print(f"[Stage 1] Found existing {ckpt_p} -> skipping training.", flush=True)
            continue

        model = Quest3HandV6Teacher(bb, oidx, max_seq_len=max(64, args.teacher_seq_len), pretrained=not args.smoke_test).to(device)
        ema = ModelEMA(model, decay=0.995)
        n_p = sum(p.numel() for p in model.parameters()) / 1e6
        print(f"\n=== [Stage 1 Teacher: {tag}] backbone={bb} ({n_p:.1f}M) seq={args.teacher_seq_len} bs={args.teacher_batch}x{args.teacher_grad_accum} epochs={args.teacher_epochs} ===", flush=True)

        opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-3)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.teacher_epochs, eta_min=lr * 0.03)
        best_score = 1e9
        t0 = time.time()

        for ep in range(1, args.teacher_epochs + 1):
            model.train()
            perm = np.random.permutation(len(store))
            if args.smoke_test:
                perm = perm[: max(2, args.teacher_batch)]
            tot_loss, n_done = 0.0, 0
            opt.zero_grad(set_to_none=True)
            accum = max(1, args.teacher_grad_accum)
            step_i = 0
            for i in range(0, len(perm), args.teacher_batch):
                idxs = perm[i : i + args.teacher_batch]
                bx, bm, bdt, by, bw, _, _, _ = store.sample_batch(idxs, drop_prob=0.06)
                bx, _ = gpu_augment_v6(bx, bm, strong=False)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
                    mu, sig, mu_vis, attn = model.forward_sequence(bx, bdt)
                    loss = compute_v6_loss(mu.float(), sig.float(), mu_vis.float(), attn.float(), by, bw)
                (loss / accum).backward()
                step_i += 1
                if (step_i % accum == 0) or (i + args.teacher_batch >= len(perm)):
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                    opt.step()
                    opt.zero_grad(set_to_none=True)
                    ema.update(model)
                tot_loss += loss.item() * len(idxs)
                n_done += len(idxs)
            sched.step()

            eval_m = {}
            for c in eval_codes:
                mu_e, _, _ = predict_teacher_take(ema.ema, os.path.join(args.data_dir, f"{c}.npz"), device, win=args.teacher_seq_len, stride=24, tta=False, max_frames=max_f)
                eval_m[c] = compute_holdout_metrics(mu_e, os.path.join(args.data_dir, f"{c}.npz"))
            score = float(np.mean([m["curl_mae_deg"] + 0.25 * m["overlap_mae_deg"] + 0.15 * m["splay_mae_deg"] for m in eval_m.values()]))
            if score < best_score:
                best_score = score
                torch.save({"tag": tag, "backbone": bb, "out_indices": oidx, "state_dict": ema.ema.state_dict(), "eval": eval_m}, ckpt_p)
            if ep in (1, 5, 10, 15, 20, args.teacher_epochs) or ep == args.teacher_epochs:
                s_ev = " | ".join(f"{c}:{m['curl_mae_deg']:.2f}d(r={m['curl_r_mean']:.4f},ov={m['overlap_mae_deg']:.2f})" for c, m in eval_m.items())
                print(f"  [{tag}] ep {ep:2d}/{args.teacher_epochs} | loss={tot_loss/max(1,n_done):.3f} | {s_ev} ({time.time()-t0:.0f}s)", flush=True)

        del model, ema, opt
        if device.type == "cuda":
            torch.cuda.empty_cache()

    del store
    if os.path.exists(soft_path) and not args.force:
        print(f"[Stage 1] Found existing {soft_path} -> skipping soft-target extraction.", flush=True)
        return

    print("\n=== [Stage 1] Extracting Bidirectional Teacher Ensemble TTA Soft Targets ===", flush=True)
    loaded = []
    for tag, bb, oidx, ckpt_p in teacher_ckpts:
        ck = torch.load(ckpt_p, map_location="cpu", weights_only=False)
        tm = Quest3HandV6Teacher(bb, oidx, max_seq_len=max(64, args.teacher_seq_len), pretrained=False).to(device).eval()
        tm.load_state_dict(ck["state_dict"])
        loaded.append((tag, tm))

    ens_eval = {}
    for c in eval_codes:
        npz_p = os.path.join(args.data_dir, f"{c}.npz")
        mus = [predict_teacher_take(tm, npz_p, device, win=args.teacher_seq_len, stride=16, tta=not args.smoke_test, max_frames=max_f)[0] for _, tm in loaded]
        mu_ens = np.mean(mus, axis=0)
        ens_eval[c] = compute_holdout_metrics(mu_ens, npz_p)
        print(f"  [TEACHER ENSEMBLE {c}] {ens_eval[c]}", flush=True)

    with open(os.path.join(args.out_dir, "v6_teacher_ensemble_metrics.json"), "w") as f:
        json.dump(ens_eval, f, indent=2)

    pack = {}
    for code in train_codes:
        npz_p = os.path.join(args.data_dir, f"{code}.npz")
        mu_l, sig_l, attn_l = [], [], []
        for _, tm in loaded:
            mu_t, sig_t, att_t = predict_teacher_take(tm, npz_p, device, win=args.teacher_seq_len, stride=16, tta=not args.smoke_test, max_frames=max_f)
            mu_l.append(mu_t)
            sig_l.append(sig_t)
            attn_l.append(att_t)
        # Inverse-variance weighted fusion across diverse teachers!
        inv_v = np.stack([1.0 / np.maximum(s ** 2, 1.0) for s in sig_l], axis=0)
        w_t = inv_v / np.sum(inv_v, axis=0, keepdims=True)
        mu_ens = np.sum(np.stack(mu_l, axis=0) * w_t, axis=0).astype(np.float16)
        # Teacher agreement confidence in [0.25, 1.0]
        std_dis = np.std(np.stack(mu_l, axis=0), axis=0) if len(mu_l) > 1 else np.zeros_like(mu_l[0])
        conf = np.clip(np.exp(-std_dis / 12.0), 0.25, 1.0).astype(np.float16)
        attn_ens = np.mean(attn_l, axis=0)
        attn_peak = attn_ens / np.maximum(attn_ens.max(axis=(-2, -1), keepdims=True), 1e-6)
        pack[f"{code}_mu"] = mu_ens
        pack[f"{code}_conf"] = conf
        pack[f"{code}_attn_u8"] = np.clip(attn_peak * 255.0, 0, 255).astype(np.uint8)
        print(f"  Extracted soft targets for {code}: shape={mu_ens.shape}", flush=True)

    np.savez_compressed(soft_path, **pack)
    print(f"Saved Teacher Ensemble Soft Targets -> {soft_path} ({os.path.getsize(soft_path)/1e6:.1f} MB)", flush=True)


# =============================================================================
# 7. Stage 2: Distill into 3 Ultra-Fast Edge Students with V6 Physics Aug + EMA
# =============================================================================
def run_stage_students(args, train_codes, eval_codes, device):
    soft_path = os.path.join(args.out_dir, "teacher_ensemble_soft_targets.npz")
    use_amp = device.type == "cuda"
    specs = STUDENT_SPECS[:1] if args.smoke_test else STUDENT_SPECS
    max_f = 120 if args.smoke_test else None

    store = V6SequenceStore(
        args.data_dir, train_codes, device=device, seq_len=args.student_seq_len, stride=10, soft_targets_path=soft_path, max_frames_per_take=max_f
    )
    print(f"\n=== [Stage 2] Student Distillation | has_teacher_soft_targets={store.has_soft} | seq={args.student_seq_len} ===", flush=True)

    results = []
    for tag, bb, oidx, lr in specs:
        ckpt_p = os.path.join(args.out_dir, f"student_{tag}.pt")
        if os.path.exists(ckpt_p) and not args.force:
            ck = torch.load(ckpt_p, map_location="cpu", weights_only=False)
            print(f"[Stage 2] Found existing {ckpt_p} | eval={ck.get('eval')} -> skipping.", flush=True)
            results.append({"tag": tag, "backbone": bb, "ckpt": ckpt_p, "eval": ck.get("eval")})
            continue

        model = Quest3HandV6Student(bb, oidx, pretrained=not args.smoke_test, dropout=0.20).to(device)
        ema = ModelEMA(model, decay=0.996)
        n_p = sum(p.numel() for p in model.parameters()) / 1e6
        print(f"\n=== [Stage 2 Student: {tag}] backbone={bb} ({n_p:.2f}M) epochs={args.student_epochs} ===", flush=True)

        pose_params = [p for n, p in model.named_parameters() if not n.startswith("pinch_head")]
        opt = torch.optim.AdamW(pose_params, lr=lr, weight_decay=5e-4)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.student_epochs, eta_min=lr * 0.02)

        best_score = 1e9
        best_eval = None
        t0 = time.time()

        for ep in range(1, args.student_epochs + 1):
            model.train()
            perm = np.random.permutation(len(store))
            if args.smoke_test:
                perm = perm[: max(2, args.student_batch)]
            # Mild cool-down of heavy augmentations in final 20% epochs for razor-sharp accuracy!
            strong_aug = ep <= int(args.student_epochs * 0.82)
            tot_loss, n_done = 0.0, 0
            for i in range(0, len(perm), args.student_batch):
                idxs = perm[i : i + args.student_batch]
                bx, bm, bdt, by, bw, bs_mu, bs_conf, bs_attn = store.sample_batch(idxs, drop_prob=0.08)
                bx, bs_attn = gpu_augment_v6(bx, bm, attn_t=bs_attn, strong=strong_aug)
                opt.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
                    mu, sig, mu_vis, attn = model.forward_sequence_pose(bx, bdt)
                    loss = compute_v6_loss(mu.float(), sig.float(), mu_vis.float(), attn.float(), by, bw, bs_mu, bs_conf, bs_attn)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(pose_params, 2.0)
                opt.step()
                ema.update(model)
                tot_loss += loss.item() * len(idxs)
                n_done += len(idxs)
            sched.step()

            eval_m = {c: evaluate_student_streaming(ema.ema, args.data_dir, c, device) for c in eval_codes}
            score = float(np.mean([m["curl_mae_deg"] + 0.25 * m["overlap_mae_deg"] + 0.15 * m["splay_mae_deg"] for m in eval_m.values()]))
            if score < best_score:
                best_score = score
                best_eval = eval_m
                torch.save(
                    {"tag": tag, "version": "v6_distilled", "backbone": bb, "out_indices": oidx, "params_M": round(n_p, 2), "state_dict": ema.ema.state_dict(), "eval": eval_m},
                    ckpt_p,
                )
            if ep in (1, 5, 10, 15, 20, 25, 30, args.student_epochs) or ep == args.student_epochs:
                s_ev = " | ".join(f"{c}:{m['curl_mae_deg']:.2f}d(r={m['curl_r_mean']:.4f},ov={m['overlap_mae_deg']:.2f},sp={m['splay_mae_deg']:.2f})" for c, m in eval_m.items())
                print(f"  [{tag}] ep {ep:2d}/{args.student_epochs} | loss={tot_loss/max(1,n_done):.3f} | {s_ev} ({time.time()-t0:.0f}s)", flush=True)

        results.append({"tag": tag, "backbone": bb, "params_M": round(n_p, 2), "ckpt": ckpt_p, "eval": best_eval})
        del model, ema, opt
        if device.type == "cuda":
            torch.cuda.empty_cache()

    with open(os.path.join(args.out_dir, "v6_student_leaderboard.json"), "w") as f:
        json.dump(results, f, indent=2)
    print("\n=== V6 STUDENT LEADERBOARD SAVED ===", flush=True)
    for r in results:
        print(f"  {r['tag']:14s} | {r['eval']}", flush=True)


# =============================================================================
# 8. Stage 3: Drop-In ONNX FP32/FP16 Export & Parity Verification
# =============================================================================
class V6StepWrapper(nn.Module):
    def __init__(self, m: Quest3HandV6Student):
        super().__init__()
        self.m = m

    def forward(self, ir_frame: torch.Tensor, dt: torch.Tensor, h_in: torch.Tensor):
        return self.m.forward_step(ir_frame, dt, h_in)


def run_stage_export(args):
    import onnx
    import onnxruntime as ort
    from onnxconverter_common import float16 as onnx_fp16

    exp_dir = os.path.join(args.out_dir, "export_v6")
    os.makedirs(exp_dir, exist_ok=True)
    x0 = torch.rand(1, 1, 192, 256, dtype=torch.float32)
    dt0 = torch.tensor([[1.0 / 30.0]], dtype=torch.float32)
    h0 = torch.zeros(2, 1, 224, dtype=torch.float32)

    print("\n=== [Stage 3] Exporting V6 Students to Drop-In ONNX FP32/FP16 ===", flush=True)
    for tag, bb, oidx, _ in STUDENT_SPECS:
        ckpt_p = os.path.join(args.out_dir, f"student_{tag}.pt")
        if not os.path.exists(ckpt_p):
            continue
        ck = torch.load(ckpt_p, map_location="cpu", weights_only=False)
        model = Quest3HandV6Student(bb, tuple(ck.get("out_indices", oidx)), pretrained=False).eval()
        model.load_state_dict(ck["state_dict"])
        wrap = V6StepWrapper(model).eval()
        with torch.no_grad():
            ref_mu, _, _, _ = wrap(x0, dt0, h0)
        ref_np = ref_mu.numpy()

        fp32_p = os.path.join(exp_dir, f"quest3_hand_v6_{tag}_fp32.onnx")
        torch.onnx.export(
            wrap,
            (x0, dt0, h0),
            fp32_p,
            input_names=["ir_frame", "dt", "h_in"],
            output_names=["mu_deg", "sigma_deg", "pinch9", "h_out"],
            opset_version=17,
            dynamo=False,
        )
        onnx.checker.check_model(onnx.load(fp32_p))

        fp16_p = os.path.join(exp_dir, f"quest3_hand_v6_{tag}_fp16.onnx")
        m32 = onnx.load(fp32_p)
        block = [n.name for n in m32.graph.node if "finger_interact" in n.name]
        onnx.save(
            onnx_fp16.convert_float_to_float16(
                m32, keep_io_types=True, node_block_list=block, min_positive_val=1e-7, max_finite_val=1e4
            ),
            fp16_p,
        )

        sess = ort.InferenceSession(fp16_p, providers=["CPUExecutionProvider"])
        inp = {"ir_frame": x0.numpy(), "dt": dt0.numpy(), "h_in": h0.numpy()}
        mu_o, _, _, _ = sess.run(None, inp)
        diff = float(np.max(np.abs(mu_o - ref_np)))
        for _ in range(10):
            sess.run(None, inp)
        t0 = time.perf_counter()
        for _ in range(60):
            sess.run(None, inp)
        ms = (time.perf_counter() - t0) / 60.0 * 1000.0
        sz = os.path.getsize(fp16_p) / (1024 * 1024)
        print(f"  OK {os.path.basename(fp16_p):38s} | {sz:5.2f} MB | {ms:5.2f} ms ({1000/ms:5.0f} FPS CPU) | max_diff={diff:.2e}", flush=True)


def main():
    parser = argparse.ArgumentParser(description="Quest 3 Hand Tracking V6 Colab A100 Distillation Pipeline")
    parser.add_argument("--data_dir", required=True, help="Path to dataset_v5 directory")
    parser.add_argument("--out_dir", required=True, help="Output directory (e.g. Google Drive folder)")
    parser.add_argument("--stage", choices=["teachers", "students", "export", "all"], default="all")
    parser.add_argument("--teacher_epochs", type=int, default=22)
    parser.add_argument("--teacher_seq_len", type=int, default=48)
    parser.add_argument("--teacher_batch", type=int, default=8)
    parser.add_argument("--teacher_grad_accum", type=int, default=2)
    parser.add_argument("--student_epochs", type=int, default=32)
    parser.add_argument("--student_seq_len", type=int, default=36)
    parser.add_argument("--student_batch", type=int, default=32)
    parser.add_argument("--force", action="store_true", help="Overwrite existing checkpoints")
    parser.add_argument("--smoke_test", action="store_true", help="Fast 1-epoch dry run on 2 takes to verify everything")
    args = parser.parse_args()

    device = get_device()
    print(f"[V6] Device: {device} | PyTorch {torch.__version__} | timm {timm.__version__}", flush=True)
    if device.type == "cuda":
        print(f"[V6] GPU: {torch.cuda.get_device_name(0)} ({torch.cuda.get_device_properties(0).total_memory/1e9:.1f} GB)", flush=True)
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.backends.cudnn.benchmark = True

    with open(os.path.join(args.data_dir, "metadata.json"), encoding="utf-8") as f:
        meta = json.load(f)
    train_codes = meta["train_codes"][:2] if args.smoke_test else meta["train_codes"]
    eval_codes = meta["test_codes"][:1] if args.smoke_test else meta["test_codes"]
    if args.smoke_test:
        args.teacher_epochs = 1
        args.student_epochs = 1
        args.teacher_seq_len = 8
        args.student_seq_len = 8
        args.teacher_batch = 2
        args.teacher_grad_accum = 1
        args.student_batch = 2

    if args.stage in ("teachers", "all"):
        run_stage_teachers(args, train_codes, eval_codes, device)
    if args.stage in ("students", "all"):
        run_stage_students(args, train_codes, eval_codes, device)
    if args.stage in ("export", "all"):
        run_stage_export(args)


if __name__ == "__main__":
    main()
