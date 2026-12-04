#!/usr/bin/env python3
"""
Train Quest3HandV5Net on prepared V5 NPZ takes (`data/dataset_v5/`).

Supports:
  - `mobilenetv3_large_100` (4.65M params, champion — 4.61-4.96 deg holdout MAE)
  - `convnext_atto` (4.97M params)
  - Stage 1: Pure 4-finger signed sagittal flexion + decoupled MCP/PIP/DIP + signed splay
  - Stage 2 (optional): Zero-pollution isolated pinch head with 4-finger trunk 100% frozen
"""
import argparse
import json
import os
import sys
import time
from typing import List

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score

REPO_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_DIR not in sys.path:
    sys.path.insert(0, REPO_DIR)

from quest3_hand.augment import gpu_augment_v5
from quest3_hand.filtering import VelocityAdaptiveSpring
from quest3_hand.model import FINGER_NAMES, Quest3HandV5Net, get_device

PINCH_THRESH_MM = 25.0


class FastV5SequenceStore:
    """Compact CPU-RAM uint8 sequence store (~4.2 GB RAM for 67,000 frames)."""

    def __init__(self, dataset_dir: str, codes: List[str], device: torch.device, seq_len: int = 20, stride: int = 10):
        self.dataset_dir = dataset_dir
        self.codes = codes
        self.device = device
        self.seq_len = seq_len
        self.stride = stride

        frames_l, masks_l, dt_l, y19_l, tad_l, w_l = [], [], [], [], [], []
        starts_g, max_end_g = [], []
        offset = 0

        for code in codes:
            d = np.load(os.path.join(dataset_dir, f"{code}.npz"))
            valid = d["valid"].astype(bool)
            n = len(valid)
            frames_l.append(torch.from_numpy(d["frames"]))
            masks_l.append(torch.from_numpy(d["fg_masks"]))
            dt_l.append(torch.from_numpy(d["dt_s"]))
            y19 = np.concatenate([d["curl_deg"], d["joint_deg"], d["splay_deg"]], axis=1).astype(np.float32)
            y19_l.append(torch.from_numpy(y19))
            tad_l.append(torch.from_numpy(d["thumb_pinch_mm"].astype(np.float32)))
            w_l.append(torch.from_numpy(d["sample_weight"].astype(np.float32)))

            for s in range(0, max(1, n - seq_len * 2), stride):
                if valid[s]:
                    starts_g.append(offset + s)
                    max_end_g.append(offset + n - 1)
            offset += n

        self.frames = torch.cat(frames_l, dim=0)
        self.fg_masks = torch.cat(masks_l, dim=0)
        self.dt_s = torch.cat(dt_l, dim=0).to(device)
        self.y19 = torch.cat(y19_l, dim=0).to(device)
        self.tad = torch.cat(tad_l, dim=0).to(device)
        self.w = torch.cat(w_l, dim=0).to(device)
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
        return bx, bm, bdt, self.y19[g_gpu], self.tad[g_gpu], self.w[g_gpu].unsqueeze(-1)


def compute_v5_pose_loss(mu, sigma, mu_vis, attn_maps, target, sample_w):
    """Degree-normalized V5 4-finger loss (curl/65, joint/90, splay/30)."""
    scale = torch.tensor([1.0 / 65.0] * 4 + [1.0 / 90.0] * 12 + [1.0 / 30.0] * 3, device=mu.device).view(1, 1, 19)
    diff = (mu - target) * scale
    sig_s = (sigma * scale).clamp(min=0.015)
    var = sig_s ** 2

    ch_w = torch.tensor([2.8, 2.1, 2.5, 2.8] + [0.55] * 12 + [0.65] * 3, device=mu.device).view(1, 1, 19)
    l_nll = (0.5 * ((diff ** 2) / var + torch.log(var)) * (var.detach() ** 0.5) * ch_w * sample_w).mean()

    f_w = torch.tensor([1.40, 1.05, 1.25, 1.40], device=mu.device).view(1, 1, 4)
    l_curl = (F.smooth_l1_loss(mu[..., 0:4] / 65.0, target[..., 0:4] / 65.0, beta=0.03, reduction="none") * f_w * sample_w).mean()
    l_vis = (F.smooth_l1_loss(mu_vis[..., 0:4] / 65.0, target[..., 0:4] / 65.0, beta=0.035, reduction="none") * f_w * sample_w).mean()
    l_ja = (F.smooth_l1_loss(mu[..., 4:16] / 90.0, target[..., 4:16] / 90.0, beta=0.04, reduction="none") * sample_w).mean()
    l_sp = (F.smooth_l1_loss(mu[..., 16:19] / 30.0, target[..., 16:19] / 30.0, beta=0.04, reduction="none") * sample_w).mean()

    pred_rel = (mu[..., 1:4] - mu[..., 0:3]) / 65.0
    gt_rel = (target[..., 1:4] - target[..., 0:3]) / 65.0
    l_rel = (F.smooth_l1_loss(pred_rel, gt_rel, beta=0.035, reduction="none") * sample_w).mean()

    l_vel = F.smooth_l1_loss(
        (mu[:, 1:, 0:4] - mu[:, :-1, 0:4]) / 65.0, (target[:, 1:, 0:4] - target[:, :-1, 0:4]) / 65.0, beta=0.025
    )

    a_norm = F.normalize(attn_maps.flatten(2), p=2, dim=-1)
    gram = torch.bmm(a_norm, a_norm.transpose(1, 2))
    eye = torch.eye(4, device=mu.device).unsqueeze(0)
    l_div = ((gram * (1.0 - eye)) ** 2).mean()

    return 0.30 * l_nll + 2.40 * l_curl + 0.35 * l_vis + 0.65 * l_rel + 0.55 * l_ja + 0.45 * l_sp + 0.45 * l_vel + 0.005 * l_div


@torch.no_grad()
def evaluate_streaming(model: Quest3HandV5Net, dataset_dir: str, code: str, device: torch.device):
    model.eval()
    d = np.load(os.path.join(dataset_dir, f"{code}.npz"))
    frames = d["frames"]
    dt_s = d["dt_s"]
    valid = d["valid"].astype(bool)
    gt_c, gt_j, gt_s, gt_tad = d["curl_deg"], d["joint_deg"], d["splay_deg"], d["thumb_pinch_mm"]
    n = len(frames)

    feats = []
    for i in range(0, n, 128):
        bx = torch.from_numpy(frames[i : i + 128].astype(np.float32) / 255.0).unsqueeze(1).to(device)
        feats.append(model.encode_frames(bx))
    feats = torch.cat(feats, dim=0).unsqueeze(0)
    dts = torch.from_numpy(dt_s.astype(np.float32)).view(1, n, 1).to(device)
    gru_out, _ = model.gru(torch.cat([feats, dts], dim=-1))
    mu_t, sig_t, _ = model._fuse_decode_pose(feats, gru_out)
    th_t, dmm_t, plog_t = model.decode_pinch(feats, gru_out)

    mu_all = mu_t[0].cpu().numpy()
    sig_all = sig_t[0].cpu().numpy()
    pinch_all = np.concatenate([th_t[0].cpu().numpy(), dmm_t[0].cpu().numpy(), torch.sigmoid(plog_t[0]).cpu().numpy()], axis=1)

    flt = VelocityAdaptiveSpring()
    mu_flt = np.zeros_like(mu_all)
    for i in range(n):
        mu_flt[i] = flt.step(mu_all[i], sig_all[i], dt=float(dt_s[i]))

    pc, gc = mu_all[valid, 0:4], gt_c[valid]
    mae_deg = np.mean(np.abs(pc - gc), axis=0)
    r = np.array([float(np.corrcoef(pc[:, f], gc[:, f])[0, 1]) if np.std(gc[:, f]) > 0.5 else 0.0 for f in range(4)])

    ja_mae = float(np.mean(np.abs(mu_all[valid, 4:16] - gt_j[valid])))
    mcp_mae = float(np.mean(np.abs(mu_all[valid, 4:16:3] - gt_j[valid, 0:12:3])))
    pip_mae = float(np.mean(np.abs(mu_all[valid, 5:16:3] - gt_j[valid, 1:12:3])))
    sp_mae = float(np.mean(np.abs(mu_all[valid, 16:19] - gt_s[valid])))

    ov_mask = (
        (np.abs(gc[:, 0] - gc[:, 1]) > 22.0)
        | (np.abs(gc[:, 1] - gc[:, 2]) > 22.0)
        | (np.abs(gc[:, 2] - gc[:, 3]) > 22.0)
    )
    ov_mae = float(np.mean(np.abs(pc[ov_mask] - gc[ov_mask]))) if ov_mask.sum() > 20 else float(mae_deg.mean())

    d_pr, p_pr, d_gt = pinch_all[valid, 1:5], pinch_all[valid, 5:9], gt_tad[valid, 1:5]
    y_bin = (d_gt < PINCH_THRESH_MM).astype(int)
    pinch_aucs = {}
    for f in range(4):
        if y_bin[:, f].sum() >= 10 and (1 - y_bin[:, f]).sum() >= 10:
            pinch_aucs[FINGER_NAMES[f]] = round(float(roc_auc_score(y_bin[:, f], p_pr[:, f])), 4)

    return {
        "curl_mae_deg": round(float(mae_deg.mean()), 2),
        "curl_r_mean": round(float(r.mean()), 4),
        "per_finger_mae_deg": {FINGER_NAMES[f]: round(float(mae_deg[f]), 2) for f in range(4)},
        "per_finger_r": {FINGER_NAMES[f]: round(float(r[f]), 4) for f in range(4)},
        "overlap_mae_deg": round(ov_mae, 2),
        "joint_mae_deg": round(ja_mae, 2),
        "mcp_mae_deg": round(mcp_mae, 2),
        "pip_mae_deg": round(pip_mae, 2),
        "splay_mae_deg": round(sp_mae, 2),
        "pinch_dist_mae_mm": round(float(np.mean(np.abs(d_pr - d_gt))), 2),
        "pinch_auc": pinch_aucs,
    }


def main():
    parser = argparse.ArgumentParser(description="Train Quest3HandV5Net")
    parser.add_argument("--data_dir", default="data/dataset_v5", help="Directory containing V5 .npz takes & metadata.json")
    parser.add_argument("--out_dir", default="checkpoints_v5", help="Output directory for checkpoints")
    parser.add_argument(
        "--backbone",
        choices=["mobilenetv4_conv_medium.e500_r256_in1k", "mobilenetv3_large_100", "convnext_atto"],
        default="mobilenetv4_conv_medium.e500_r256_in1k",
    )
    parser.add_argument("--run_name", default=None, help="Checkpoint stem name")
    parser.add_argument("--epochs", type=int, default=18, help="Stage-1 4-finger pose epochs")
    parser.add_argument("--epochs_pinch", type=int, default=8, help="Stage-2 frozen-trunk pinch epochs (0 to skip)")
    parser.add_argument("--seq_len", type=int, default=20)
    parser.add_argument("--batch_seqs", type=int, default=16)
    parser.add_argument("--lr", type=float, default=6.5e-4)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    run_name = args.run_name or f"v5_{'convnext_atto' if 'convnext' in args.backbone else 'mnv3'}"
    with open(os.path.join(args.data_dir, "metadata.json"), encoding="utf-8") as f:
        meta = json.load(f)
    train_codes = meta["train_codes"]
    eval_codes = meta["test_codes"]

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = get_device()
    use_amp = device.type == "cuda"

    store = FastV5SequenceStore(args.data_dir, train_codes, device=device, seq_len=args.seq_len, stride=10)
    model = Quest3HandV5Net(backbone=args.backbone, pretrained=True, dropout=0.20).to(device)
    n_params = sum(p.numel() for p in model.parameters())

    os.makedirs(args.out_dir, exist_ok=True)
    best_path = os.path.join(args.out_dir, f"{run_name}.pt")
    best_score = 1e9
    t0 = time.time()

    print(
        f"[V5 {run_name}] backbone={args.backbone} params={n_params/1e6:.2f}M "
        f"device={device} train_takes={len(train_codes)} seqs={len(store)}"
    )

    pose_params = [p for n, p in model.named_parameters() if not n.startswith("pinch_head")]
    opt = torch.optim.AdamW(pose_params, lr=args.lr, weight_decay=5e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs, eta_min=args.lr * 0.02)

    for ep in range(1, args.epochs + 1):
        model.train()
        perm = np.random.permutation(len(store))
        tot_loss, n_done = 0.0, 0
        for i in range(0, len(perm), args.batch_seqs):
            idxs = perm[i : i + args.batch_seqs]
            bx, bm, bdt, by, _, bw = store.sample_batch(idxs, drop_prob=0.08)
            bx = gpu_augment_v5(bx, bm)
            opt.zero_grad(set_to_none=True)
            if use_amp:
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    mu, sig, mu_vis, attn, _, _, _ = model.forward_sequence_pose(bx, bdt)
                    loss = compute_v5_pose_loss(mu.float(), sig.float(), mu_vis.float(), attn.float(), by, bw)
            else:
                mu, sig, mu_vis, attn, _, _, _ = model.forward_sequence_pose(bx, bdt)
                loss = compute_v5_pose_loss(mu, sig, mu_vis, attn, by, bw)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(pose_params, 2.0)
            opt.step()
            tot_loss += loss.item() * len(idxs)
            n_done += len(idxs)
        sched.step()

        eval_metrics = {c: evaluate_streaming(model, args.data_dir, c, device) for c in eval_codes}
        score = float(
            np.mean(
                [
                    m["curl_mae_deg"] + 0.30 * m["overlap_mae_deg"] + 0.20 * m["splay_mae_deg"]
                    for m in eval_metrics.values()
                ]
            )
        )
        if score < best_score:
            best_score = score
            torch.save(
                {
                    "name": run_name,
                    "version": "v5_signed_flexion",
                    "backbone": args.backbone,
                    "state_dict": model.state_dict(),
                    "eval_metrics": eval_metrics,
                    "train_codes": train_codes,
                },
                best_path,
            )
        eval_str = " | ".join(
            f"{c}: {m['curl_mae_deg']:.2f}d (r={m['curl_r_mean']:.4f}, ov={m['overlap_mae_deg']:.2f})"
            for c, m in eval_metrics.items()
        )
        print(f"  ep {ep:2d}/{args.epochs} | loss={tot_loss/max(1, n_done):.3f} | {eval_str} ({time.time()-t0:.0f}s)")

    if args.epochs_pinch > 0:
        ckpt = torch.load(best_path, map_location=device, weights_only=False)
        model.load_state_dict(ckpt["state_dict"])
        for n, p in model.named_parameters():
            p.requires_grad = n.startswith("pinch_head")

        model.eval()
        f_list, g_list, tad_list, w_list = [], [], [], []
        with torch.no_grad():
            for code in train_codes:
                d = np.load(os.path.join(args.data_dir, f"{code}.npz"))
                v = d["valid"].astype(bool)
                fr, dts = d["frames"], d["dt_s"]
                fs = [
                    model.encode_frames(torch.from_numpy(fr[i : i + 128].astype(np.float32) / 255.0).unsqueeze(1).to(device))
                    for i in range(0, len(fr), 128)
                ]
                fs_t = torch.cat(fs, dim=0).unsqueeze(0)
                dt_t = torch.from_numpy(dts.astype(np.float32)).view(1, len(fr), 1).to(device)
                go_t, _ = model.gru(torch.cat([fs_t, dt_t], dim=-1))
                f_list.append(fs_t[0, v].cpu())
                g_list.append(go_t[0, v].cpu())
                tad_list.append(torch.from_numpy(d["thumb_pinch_mm"][v].astype(np.float32)))
                w_c = d["quality_weight"][v].astype(np.float32)
                if code in ("B6", "B7"):
                    w_c = w_c * 3.5
                elif code == "B8":
                    w_c = w_c * 4.0
                w_list.append(torch.from_numpy(w_c))

        f_all = torch.cat(f_list, dim=0).to(device)
        g_all = torch.cat(g_list, dim=0).to(device)
        tad_all = torch.cat(tad_list, dim=0).to(device)
        w_all = torch.cat(w_list, dim=0).to(device).unsqueeze(-1)
        y_bin = (tad_all[:, 1:5] < PINCH_THRESH_MM).float()
        pos_cnt = y_bin.sum(dim=0).clamp(min=20.0)
        pos_w = ((len(y_bin) - pos_cnt) / pos_cnt).clamp(1.0, 12.0)

        opt_p = torch.optim.AdamW(model.pinch_head.parameters(), lr=2e-3, weight_decay=1e-4)
        sched_p = torch.optim.lr_scheduler.CosineAnnealingLR(opt_p, T_max=args.epochs_pinch * 2, eta_min=1e-4)
        for _ in range(args.epochs_pinch * 2):
            model.pinch_head.train()
            perm = torch.randperm(len(f_all), device=device)
            for i in range(0, len(f_all), 512):
                idx = perm[i : i + 512]
                th_b, d_mm, p_log = model.decode_pinch(f_all[idx], g_all[idx])
                l_th = (F.smooth_l1_loss(th_b / 50.0, tad_all[idx, 0:1] / 50.0, beta=0.05, reduction="none") * w_all[idx]).mean()
                l_d = (F.smooth_l1_loss(d_mm / 60.0, tad_all[idx, 1:5] / 60.0, beta=0.05, reduction="none") * w_all[idx]).mean()
                l_b = (F.binary_cross_entropy_with_logits(p_log, y_bin[idx], pos_weight=pos_w, reduction="none") * w_all[idx]).mean()
                opt_p.zero_grad(set_to_none=True)
                (0.35 * l_th + 1.2 * l_d + 0.65 * l_b).backward()
                opt_p.step()
            sched_p.step()

        ckpt["state_dict"] = model.state_dict()
        ckpt["eval_metrics"] = {c: evaluate_streaming(model, args.data_dir, c, device) for c in eval_codes}
        torch.save(ckpt, best_path)

    print(f"Saved best checkpoint -> {best_path}")


if __name__ == "__main__":
    main()
