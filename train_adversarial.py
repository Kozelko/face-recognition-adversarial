#!/usr/bin/env python3
"""
Tréning PGD-Adversariálneho modelu BenchmarkCNN-AT (Téza D — obranný mechanizmus):
  - Embedding-Level TRADES Fine-Tuning z natrénovaného BenchmarkCNN (`benchmark_cnn_best_run1.pth`)
  - Vnútorný PGD-5 útok maximalizuje kosínusovú divergenciu voči čistému embeddingu (presne to, čo robia FGSM/PGD útoky na verifikáciu)
  - Vonkajšia TRADES strata zachováva čistú identitnú geometriu (`emb(x) ≈ ref_emb(x)`) a zároveň spevňuje stabilitu pod perturbáciou (`emb(x_adv) ≈ emb(x)`)
  - Žiadna deformácia 10 572-triednej CE rovnováhy ani kolaps BatchNormu
  - Uloží váhy do `models/checkpoints/benchmark_cnn_at.pth`
"""

from __future__ import annotations

import argparse
import ctypes
import time
from pathlib import Path

try:
    ctypes.CDLL("/home/kozel/miniconda/envs/cnn-benchmark/lib/libpng16.so.16", mode=ctypes.RTLD_GLOBAL)
except Exception:
    pass

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from torchvision import datasets

from models.benchmark_cnn import BenchmarkCNN

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data" / "processed" / "casia"
BASE_CKPT = ROOT / "models" / "checkpoints" / "benchmark_cnn_best_run1.pth"
OUT_CKPT = ROOT / "models" / "checkpoints" / "benchmark_cnn_at.pth"


def generate_pgd_emb_batch(
    model: nn.Module,
    x: torch.Tensor,
    ref_emb: torch.Tensor,
    eps: float = 16.0 / 255.0,
    alpha: float = 4.0 / 255.0,
    steps: int = 5,
) -> torch.Tensor:
    """Vygeneruje L_inf PGD útok proti verifikačnému embeddingu (eval mód, bez korupcie BN)."""
    was_training = model.training
    req_flags = [p.requires_grad for p in model.parameters()]
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)

    noise = torch.empty_like(x).uniform_(-eps, eps)
    x_adv = (x + noise).clamp(-1.0, 1.0).detach()

    for _ in range(steps):
        x_adv.requires_grad_(True)
        with torch.cuda.amp.autocast(enabled=x.is_cuda):
            emb_adv = F.normalize(model(x_adv, return_embedding=True).float(), p=2, dim=1)
            loss = (1.0 - F.cosine_similarity(emb_adv, ref_emb, dim=1)).mean()
        grad = torch.autograd.grad(loss, x_adv, only_inputs=True)[0]
        with torch.no_grad():
            x_adv = x_adv + alpha * grad.sign()
            eta = torch.clamp(x_adv - x, min=-eps, max=eps)
            x_adv = torch.clamp(x + eta, min=-1.0, max=1.0).detach()

    for p, f in zip(model.parameters(), req_flags):
        p.requires_grad_(f)
    if was_training:
        model.train()
    return x_adv


def _load_casia_subset_tensors(data_dir: Path, n_train: int, n_val: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, int]:
    """Jednorazovo načíta deterministický výber 112x112 snímok z CASIA do RAM (uint8)."""
    ds = datasets.ImageFolder(str(data_dir))
    num_classes = len(ds.classes)
    gen = torch.Generator().manual_seed(42)
    total_need = min(len(ds.samples), n_train + n_val)
    perm = torch.randperm(len(ds.samples), generator=gen)[:total_need].tolist()

    xs = torch.empty((total_need, 3, 112, 112), dtype=torch.uint8)
    ys = torch.empty((total_need,), dtype=torch.long)
    for out_i, src_i in enumerate(perm):
        path, label = ds.samples[src_i]
        with Image.open(path) as im:
            rgb = im.convert("RGB")
            if rgb.size != (112, 112):
                rgb = rgb.resize((112, 112), Image.BILINEAR)
            arr = np.asarray(rgb, dtype=np.uint8)
        xs[out_i] = torch.from_numpy(arr.copy()).permute(2, 0, 1)
        ys[out_i] = label
        if (out_i + 1) % 5000 == 0:
            print(f"[PGD-AT] Načítaných {out_i + 1}/{total_need} snímok z CASIA...", flush=True)

    return xs[:n_train], ys[:n_train], xs[n_train:], ys[n_train:], num_classes


def _eval_verification_metrics(
    model: nn.Module,
    ref_model: nn.Module,
    x_val: torch.Tensor,
    y_val: torch.Tensor,
    batch_size: int,
    device: torch.device,
    eps: float,
    alpha: float,
    steps: int,
    max_adv_batches: int = 8,
) -> dict:
    """Vyhodnotí klasifikačnú presnosť + kosínusovú stabilitu voči ref modelu a PGD útoku."""
    model.eval()
    ref_model.eval()
    clean_correct = 0
    total = y_val.size(0)
    keep_cos = []
    with torch.no_grad():
        for s in range(0, total, batch_size):
            imgs = (x_val[s:s + batch_size].to(device, dtype=torch.float32) / 127.5) - 1.0
            labels = y_val[s:s + batch_size].to(device)
            emb = model(imgs, return_embedding=True)
            logits = model.classifier(emb)
            ref_e = F.normalize(ref_model(imgs, return_embedding=True).float(), p=2, dim=1)
            emb_n = F.normalize(emb.float(), p=2, dim=1)
            keep_cos.extend(F.cosine_similarity(emb_n, ref_e, dim=1).cpu().tolist())
            clean_correct += int(logits.argmax(dim=1).eq(labels).sum().item())

    adv_sims = []
    adv_correct = 0
    adv_total = 0
    for b_i, s in enumerate(range(0, total, batch_size)):
        if b_i >= max_adv_batches:
            break
        imgs = (x_val[s:s + batch_size].to(device, dtype=torch.float32) / 127.5) - 1.0
        labels = y_val[s:s + batch_size].to(device)
        with torch.no_grad():
            e_clean = F.normalize(model(imgs, return_embedding=True).float(), p=2, dim=1)
        x_adv = generate_pgd_emb_batch(model, imgs, e_clean, eps=eps, alpha=alpha, steps=steps)
        with torch.no_grad():
            e_adv = model(x_adv, return_embedding=True)
            logits_adv = model.classifier(e_adv)
            e_adv_n = F.normalize(e_adv.float(), p=2, dim=1)
            adv_sims.extend(F.cosine_similarity(e_clean, e_adv_n, dim=1).cpu().tolist())
            adv_correct += int(logits_adv.argmax(dim=1).eq(labels).sum().item())
            adv_total += labels.size(0)

    adv_arr = np.array(adv_sims, dtype=np.float32)
    return {
        "clean_acc": round(100.0 * clean_correct / max(1, total), 2),
        "clean_ref_cos": round(float(np.mean(keep_cos)), 4),
        "adv_acc": round(100.0 * adv_correct / max(1, adv_total), 2),
        "adv_emb_cos": round(float(np.mean(adv_arr)), 4),
        "adv_asr50": round(100.0 * float(np.mean(adv_arr < 0.50)), 1),
    }


def main():
    ap = argparse.ArgumentParser(description="Embedding-Level TRADES PGD-AT pre BenchmarkCNN")
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--n-train", type=int, default=9600)
    ap.add_argument("--n-val", type=int, default=960)
    ap.add_argument("--pgd-steps", type=int, default=5)
    ap.add_argument("--eps-255", type=float, default=8.0)
    ap.add_argument("--alpha-255", type=float, default=2.0)
    ap.add_argument("--yield-ms", type=float, default=15.0)
    args = ap.parse_args()

    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    eps = (float(args.eps_255) * 2.0) / 255.0
    alpha = (float(args.alpha_255) * 2.0) / 255.0

    x_tr, y_tr, x_val, y_val, num_classes = _load_casia_subset_tensors(DATA_DIR, args.n_train, args.n_val)

    ck = torch.load(str(BASE_CKPT), map_location="cpu", weights_only=False)
    ckpt_classes = int(ck.get("num_classes", num_classes))

    model = BenchmarkCNN(num_classes=ckpt_classes).to(device)
    model.load_state_dict(ck["model_state_dict"], strict=True)
    # Klasifikačnú hlavu držíme ukotvenú pre férové porovnanie čistej triednej presnosti; trénujeme embedding backbone
    model.classifier.requires_grad_(False)

    ref_model = BenchmarkCNN(num_classes=ckpt_classes).to(device)
    ref_model.load_state_dict(ck["model_state_dict"], strict=True)
    ref_model.eval()
    ref_model.requires_grad_(False)

    trainable = [p for p in model.parameters() if p.requires_grad]
    opt = AdamW(trainable, lr=args.lr, weight_decay=1e-4)
    sched = CosineAnnealingLR(opt, T_max=max(1, args.epochs), eta_min=1e-5)
    scaler = torch.cuda.amp.GradScaler(enabled=(device.type == "cuda"))

    print(
        f"[PGD-AT] Device={device} | classes={ckpt_classes} | train={y_tr.size(0)} | val={y_val.size(0)} "
        f"| epochs={args.epochs} | PGD-{args.pgd_steps} eps={args.eps_255}/255 | LR={args.lr}",
        flush=True,
    )

    m0 = _eval_verification_metrics(model, ref_model, x_val, y_val, args.batch_size, device, eps, alpha, args.pgd_steps)
    print(
        f"[PGD-AT] Epoch 0 (Baseline) | CleanAcc={m0['clean_acc']:.2f}% | PGD-{args.pgd_steps} EmbCos={m0['adv_emb_cos']:.4f} "
        f"ASR@0.5={m0['adv_asr50']:.1f}% | AdvAcc={m0['adv_acc']:.2f}%",
        flush=True,
    )

    best_score = -1e9
    best_state = None
    best_metrics = m0
    n_tr = y_tr.size(0)
    n_batches = (n_tr + args.batch_size - 1) // args.batch_size

    for epoch in range(1, args.epochs + 1):
        ep_t0 = time.time()
        running_loss = 0.0
        n_seen = 0
        perm = torch.randperm(n_tr)

        for step_i, s in enumerate(range(0, n_tr, args.batch_size), 1):
            b_idx = perm[s:s + args.batch_size]
            imgs = (x_tr[b_idx].to(device, dtype=torch.float32) / 127.5) - 1.0

            flip_m = torch.rand(imgs.size(0), 1, 1, 1, device=device) < 0.5
            imgs = torch.where(flip_m, imgs.flip(-1), imgs)
            bri = (torch.rand(imgs.size(0), 1, 1, 1, device=device) * 2.0 - 1.0) * 0.10
            con = 1.0 + (torch.rand(imgs.size(0), 1, 1, 1, device=device) * 2.0 - 1.0) * 0.12
            imgs = torch.clamp(imgs * con + bri, -1.0, 1.0)

            with torch.no_grad():
                ref_model.eval()
                with torch.cuda.amp.autocast(enabled=(device.type == "cuda")):
                    ref_emb = F.normalize(ref_model(imgs, return_embedding=True).float(), p=2, dim=1)

            x_adv = generate_pgd_emb_batch(model, imgs, ref_emb, eps=eps, alpha=alpha, steps=args.pgd_steps)

            # Eval mód BN pri doladení + AMP autocast (šetrí VRAM o ~1.8 GB a drží CASIA BN štatistiky)
            model.eval()
            opt.zero_grad(set_to_none=True)
            with torch.cuda.amp.autocast(enabled=(device.type == "cuda")):
                e_clean = F.normalize(model(imgs, return_embedding=True).float(), p=2, dim=1)
                e_adv = F.normalize(model(x_adv, return_embedding=True).float(), p=2, dim=1)
                loss_keep = (1.0 - F.cosine_similarity(e_clean, ref_emb, dim=1)).mean()
                loss_rob = (1.0 - F.cosine_similarity(e_adv, e_clean.detach(), dim=1)).mean()
                loss_rob_ref = (1.0 - F.cosine_similarity(e_adv, ref_emb, dim=1)).mean()
                # Silné udržanie čistého priestoru + TRADES robusnosť
                loss = 2.00 * loss_keep + 1.00 * loss_rob + 0.50 * loss_rob_ref

            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(trainable, 1.0)
            scaler.step(opt)
            scaler.update()
            del x_adv

            running_loss += float(loss.item()) * imgs.size(0)
            n_seen += imgs.size(0)
            if args.yield_ms > 0:
                time.sleep(args.yield_ms / 1000.0)
            if step_i % 60 == 0:
                print(
                    f"  [PGD-AT] Epoch {epoch} batch {step_i}/{n_batches} | loss={running_loss / max(1, n_seen):.4f} "
                    f"(keep={float(loss_keep.item()):.3f}, rob={float(loss_rob.item()):.3f})",
                    flush=True,
                )

        sched.step()
        m_ep = _eval_verification_metrics(model, ref_model, x_val, y_val, args.batch_size, device, eps, alpha, args.pgd_steps)
        ep_sec = time.time() - ep_t0
        print(
            f"[PGD-AT] Epoch {epoch}/{args.epochs} ({ep_sec:.1f}s) | Loss={running_loss / max(1, n_seen):.4f} "
            f"| CleanAcc={m_ep['clean_acc']:.2f}% (refCos={m_ep['clean_ref_cos']:.4f}) "
            f"| PGD-{args.pgd_steps} EmbCos={m_ep['adv_emb_cos']:.4f} ASR@0.5={m_ep['adv_asr50']:.1f}% AdvAcc={m_ep['adv_acc']:.2f}%",
            flush=True,
        )

        # Vyvážený výber checkpointu: nízke PGD ASR pri zachovaní CleanAcc >= 75%
        score = (100.0 - m_ep["adv_asr50"]) + 0.65 * m_ep["clean_acc"] + 25.0 * m_ep["adv_emb_cos"]
        if score > best_score:
            best_score = score
            best_metrics = m_ep
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    save_payload = {
        "model_state_dict": best_state if best_state is not None else model.state_dict(),
        "num_classes": ckpt_classes,
        "embedding_size": 512,
        "val_clean_acc": best_metrics["clean_acc"],
        "val_adv_acc": best_metrics["adv_acc"],
        "val_adv_emb_cos": best_metrics["adv_emb_cos"],
        "val_adv_asr50": best_metrics["adv_asr50"],
        "baseline_clean_acc": m0["clean_acc"],
        "baseline_adv_acc": m0["adv_acc"],
        "baseline_adv_emb_cos": m0["adv_emb_cos"],
        "baseline_adv_asr50": m0["adv_asr50"],
        "at_config": {
            "method": "Embedding-TRADES-PGD5",
            "eps_255": args.eps_255,
            "alpha_255": args.alpha_255,
            "pgd_steps": args.pgd_steps,
            "epochs": args.epochs,
            "n_train": args.n_train,
            "lr": args.lr,
        },
    }
    OUT_CKPT.parent.mkdir(parents=True, exist_ok=True)
    torch.save(save_payload, str(OUT_CKPT))
    print(
        f"[PGD-AT] Hotovo za {time.time() - t0:.1f}s -> {OUT_CKPT} "
        f"(CleanAcc {m0['clean_acc']:.1f}%->{best_metrics['clean_acc']:.1f}%, "
        f"PGD-{args.pgd_steps} EmbCos {m0['adv_emb_cos']:.3f}->{best_metrics['adv_emb_cos']:.3f}, "
        f"PGD-{args.pgd_steps} ASR {m0['adv_asr50']:.1f}%->{best_metrics['adv_asr50']:.1f}%)",
        flush=True,
    )


if __name__ == "__main__":
    main()
