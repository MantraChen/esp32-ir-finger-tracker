"""
Quest3HandV5Net — Anti-Occlusion, Zero-Lag 4-Finger Tracking Architecture.

Key components:
  - CoordConv (192x256 IR + normalized X/Y grid)
  - Multi-scale FPN (MobileNetV3-Large or ConvNeXt-Atto backbone) -> 24x32 feature map
  - 4-Finger Spatial Attention Pooling (one dedicated heatmap per finger: Index/Middle/Ring/Pinky)
  - 4-Token Transformer Self-Attention (`FingerInteractionBlock`) modeling inter-finger occlusion
  - Visual-Direct Residual + Gated 2-Layer `dt-GRU` (zero causal lag, uncertainty sigma output)
  - Optional Frozen-Trunk Isolated Pinch Head (`stop_gradient`, zero negative transfer)
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
import timm

FINGER_NAMES = ["index", "middle", "ring", "pinky"]


def get_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def make_coord_grid(h: int, w: int) -> torch.Tensor:
    yy = torch.linspace(-1.0, 1.0, h).view(1, 1, h, 1).expand(1, 1, h, w)
    xx = torch.linspace(-1.0, 1.0, w).view(1, 1, 1, w).expand(1, 1, h, w)
    return torch.cat([xx, yy], dim=1)  # (1, 2, h, w)


class FingerInteractionBlock(nn.Module):
    """Lightweight 4-token Self-Attention + FFN letting Index/Middle inform occluded Ring/Pinky."""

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
        attn_out, _ = self.attn(h, h, h, need_weights=False)
        x = x + attn_out
        x = x + self.ffn(self.norm2(x))
        return x


class Quest3HandV5Net(nn.Module):
    """
    V5/V6 Clean 4-Finger Signed-Flexion + Decoupled Joint + Signed-Splay Network
    with optional Frozen-Trunk Isolated Pinch Head (`pinch_head`).
    Supports `mobilenetv4_conv_medium.e500_r256_in1k` (8.89M, V6 champion),
    `mobilenetv3_large_100` (4.65M, V5/V6 ultra-light), and `convnext_atto` (4.97M).
    """

    def __init__(
        self,
        backbone: str = "mobilenetv4_conv_medium.e500_r256_in1k",
        fpn_dim: int = 144,
        token_dim: int = 112,
        hidden_dim: int = 224,
        num_gru_layers: int = 2,
        pretrained: bool = True,
        dropout: float = 0.20,
    ):
        super().__init__()
        self.backbone_name = backbone
        self.fpn_dim = fpn_dim
        self.token_dim = token_dim
        self.hidden_dim = hidden_dim

        self.register_buffer("coord_in", make_coord_grid(192, 256))
        self.register_buffer("coord_fpn", make_coord_grid(24, 32))

        out_idx = (1, 2, 3) if ("convnext" in backbone or "repvit" in backbone or "caformer" in backbone) else (2, 3, 4)
        self.encoder = timm.create_model(
            backbone,
            pretrained=pretrained,
            in_chans=3,
            features_only=True,
            out_indices=out_idx,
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

        vis_dim = 4 * token_dim  # 448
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
            nn.Linear(224, 57),  # 19 delta_gru + 19 gate_logit + 19 raw_sigma
        )

        # Optional Zero-Pollution Isolated Pinch Head (trained ONLY with trunk frozen)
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
        attn_flat = F.softmax(self.spatial_attn(attn_in).flatten(2), dim=-1)  # (N, 4, 768)

        finger_vis = torch.bmm(attn_flat, f_hi.flatten(2).transpose(1, 2))
        global_ctx = f_hi.mean(dim=(2, 3)).unsqueeze(1).expand(-1, 4, -1)

        tokens = self.finger_proj(torch.cat([finger_vis, global_ctx], dim=-1)) + self.finger_id_emb
        tokens = self.finger_interact(tokens)
        vis_feat = tokens.reshape(n, -1)

        if return_attn:
            return vis_feat, attn_flat.reshape(n, 4, 24, 32)
        return vis_feat

    @staticmethod
    def _decode_raw_mu(raw_mu: torch.Tensor) -> torch.Tensor:
        curl_deg = -25.0 + 120.0 * torch.sigmoid(raw_mu[..., 0:4])
        joint_deg = -40.0 + 165.0 * torch.sigmoid(raw_mu[..., 4:16])
        splay_deg = 55.0 * torch.tanh(raw_mu[..., 16:19])
        return torch.cat([curl_deg, joint_deg, splay_deg], dim=-1)

    def _fuse_decode_pose(self, feat: torch.Tensor, gru_out: torch.Tensor):
        raw_vis = self.head_vis(feat)
        temp_out = self.head_temp(torch.cat([feat, gru_out], dim=-1))
        delta_gru = temp_out[..., 0:19]
        gate = torch.sigmoid(temp_out[..., 19:38])
        raw_sig = temp_out[..., 38:57]

        raw_mu = raw_vis + gate * delta_gru
        mu = self._decode_raw_mu(raw_mu)
        mu_vis = self._decode_raw_mu(raw_vis)
        sigma = 0.8 + 25.0 * torch.sigmoid(raw_sig)
        return mu, sigma, mu_vis

    def decode_pinch(self, feat_det: torch.Tensor, gru_det: torch.Tensor):
        raw = self.pinch_head(torch.cat([feat_det, gru_det], dim=-1))
        thumb_bend = -45.0 + 140.0 * torch.sigmoid(raw[..., 0:1])
        dist_mm = 120.0 * torch.sigmoid(raw[..., 1:5])
        pinch_logits = raw[..., 5:9]
        return thumb_bend, dist_mm, pinch_logits

    def forward_sequence_pose(self, x_seq: torch.Tensor, dt_seq: torch.Tensor, h0: torch.Tensor = None):
        b, seq_len, c, h, w = x_seq.shape
        feat_flat, attn_flat = self.encode_frames(x_seq.reshape(b * seq_len, c, h, w), return_attn=True)
        feat = feat_flat.reshape(b, seq_len, -1)
        gru_out, h_n = self.gru(torch.cat([feat, dt_seq], dim=-1), h0)
        mu, sigma, mu_vis = self._fuse_decode_pose(feat, gru_out)
        return mu, sigma, mu_vis, attn_flat, feat, gru_out, h_n

    def forward_step(self, x: torch.Tensor, dt: torch.Tensor, h_in: torch.Tensor):
        feat = self.encode_frames(x)
        gru_out, h_out = self.gru(torch.cat([feat, dt], dim=-1).unsqueeze(1), h_in)
        g_sq = gru_out.squeeze(1)
        mu, sigma, _ = self._fuse_decode_pose(feat, g_sq)
        th_b, d_mm, p_log = self.decode_pinch(feat, g_sq)
        pinch9 = torch.cat([th_b, d_mm, torch.sigmoid(p_log)], dim=-1)
        return mu, sigma, pinch9, h_out


class V5StepWrapper(nn.Module):
    """Streaming single-step wrapper for ONNX export."""

    def __init__(self, model: Quest3HandV5Net):
        super().__init__()
        self.m = model

    def forward(self, ir_frame: torch.Tensor, dt: torch.Tensor, h_in: torch.Tensor):
        return self.m.forward_step(ir_frame, dt, h_in)


class V5CoreMLStaticBatch1Wrapper(nn.Module):
    """Explicit MHA + static batch=1 wrapper for clean CoreML FP16 conversion."""

    def __init__(self, model: Quest3HandV5Net):
        super().__init__()
        self.m = model
        mha = model.finger_interact.attn
        self.num_heads = mha.num_heads
        self.head_dim = mha.embed_dim // mha.num_heads

    def _explicit_mha(self, x: torch.Tensor) -> torch.Tensor:
        attn = self.m.finger_interact.attn
        qkv = F.linear(x, attn.in_proj_weight, attn.in_proj_bias)
        q, k, v = qkv.chunk(3, dim=-1)
        q = q.reshape(1, 4, self.num_heads, self.head_dim).transpose(1, 2)
        k = k.reshape(1, 4, self.num_heads, self.head_dim).transpose(1, 2)
        v = v.reshape(1, 4, self.num_heads, self.head_dim).transpose(1, 2)
        w = F.softmax(torch.matmul(q, k.transpose(-2, -1)) * (self.head_dim ** -0.5), dim=-1)
        out = torch.matmul(w, v).transpose(1, 2).reshape(1, 4, self.num_heads * self.head_dim)
        return F.linear(out, attn.out_proj.weight, attn.out_proj.bias)

    def forward(self, ir_frame: torch.Tensor, dt: torch.Tensor, h_in: torch.Tensor):
        m = self.m
        x3 = torch.cat([ir_frame, m.coord_in], dim=1)
        f2, f3, f4 = m.encoder(x3)
        p2 = m.lat2(f2)
        p3 = F.interpolate(m.lat3(f3), size=(24, 32), mode="bilinear", align_corners=False)
        p4 = F.interpolate(m.lat4(f4), size=(24, 32), mode="bilinear", align_corners=False)
        f_hi = m.fpn_fuse(p2 + p3 + p4)

        attn_in = torch.cat([f_hi, m.coord_fpn], dim=1)
        attn_flat = F.softmax(m.spatial_attn(attn_in).reshape(1, 4, 768), dim=-1)
        fpn_c = m.lat2.out_channels
        finger_vis = torch.bmm(attn_flat, f_hi.reshape(1, fpn_c, 768).transpose(1, 2))
        global_ctx = f_hi.mean(dim=(2, 3)).unsqueeze(1).repeat(1, 4, 1)

        tokens = m.finger_proj(torch.cat([finger_vis, global_ctx], dim=-1)) + m.finger_id_emb
        fi = m.finger_interact
        tokens = tokens + self._explicit_mha(fi.norm1(tokens))
        tokens = tokens + fi.ffn(fi.norm2(tokens))
        feat = tokens.reshape(1, -1)

        gru_out, h_out = m.gru(torch.cat([feat, dt], dim=-1).unsqueeze(1), h_in)
        g_sq = gru_out.squeeze(1)
        mu, sigma, _ = m._fuse_decode_pose(feat, g_sq)
        th_b, d_mm, p_log = m.decode_pinch(feat, g_sq)
        pinch9 = torch.cat([th_b, d_mm, torch.sigmoid(p_log)], dim=-1)
        return mu, sigma, pinch9, h_out
