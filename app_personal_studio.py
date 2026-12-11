#!/usr/bin/env python3
"""
Pomocný modul pre záložku „Osobný útok & Kalibrácia tlačiarne“ v `app.py`:
  1. Správa viacerých fotiek profilu (webkamera / hromadný upload / náhľad / zmazanie poslednej).
  2. Generovanie a automatické vyhodnotenie A4 kalibrácie vlastnej tlačiarne (`printer_only`, bez viazania na 1 kameru).
  3. Multi-photo + modulárny tréning `BioMesh-SpecPatch v2` (s automatickou hybridnou regularizáciou pri 1–2 fotkách)
     a export 300 DPI A4 PDF hárku na tlač.
"""

from __future__ import annotations

import os
from datetime import datetime
from pathlib import Path

import cv2
import gradio as gr
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torchvision import transforms

from attacks.constellation_patch import extract_landmarks
from attacks.ensemble_hybrid_patch import apply_patch_set, ensemble_hybrid_patch_attack, select_impostor_centroids
from attacks.hybrid_patch import (
    _camera_pipeline,
    _load_printer_calibration,
    generate_printable_sheet,
    printer_inkjet_forward,
    reload_printer_calibration,
)
from calibrate_printer_camera import (
    TARGET_JSON as CALIB_JSON_PATH,
    fit_from_photo,
    generate_calibration_target,
)
from run_iter_orchestrator import (
    _canonical_print_payload,
    _save_png_and_pdf,
    _stamp_sheet_id_badge,
)

ROOT = Path(__file__).resolve().parent
EVAL_CAPTURES_DIR = ROOT / "data" / "eval_captures"
RESULTS_DIR = ROOT / "results"

_IMG_EXTS = (".jpg", ".jpeg", ".png")
_FACE_TF = transforms.Compose([
    transforms.Resize((112, 112)),
    transforms.ToTensor(),
    transforms.Normalize([0.5, 0.5, 0.5], [0.5, 0.5, 0.5]),
])


def normalize_person_id(person_name: str | None) -> str:
    raw = str(person_name or "brandajsky_peter").strip().replace(" ", "_").lower()
    return raw if raw else "user_custom"


def list_profile_photos(person_name: str | None, dataset_dir: str | Path) -> tuple[list[str], str]:
    pid = normalize_person_id(person_name)
    pdir = Path(dataset_dir) / pid
    if not pdir.is_dir():
        return [], f"**Profil `{pid}` zatiaľ nemá fotky (0).** Odfoť alebo nahraj aspoň 4–10 záberov (mierne uhly/výrazy)."
    files = sorted(
        [str(p) for p in pdir.iterdir() if p.is_file() and p.suffix.lower() in _IMG_EXTS]
    )
    n = len(files)
    if n == 0:
        msg = f"**Profil `{pid}` má 0 fotiek.** Odfoť alebo nahraj aspoň 4–10 záberov."
    elif n < 3:
        msg = (
            f"**Profil `{pid}`: {n} fotk{'a' if n == 1 else 'y'}.** "
            "Pre nízky počet záberov sa automaticky zapne *hybridná regularizácia* proti pretrénovaniu; pre najlepší výsledok pridaj ešte 2–6 fotiek."
        )
    elif n < 8:
        msg = f"**Profil `{pid}`: {n} fotiek.** Dobrý základ (ideál pre maximálnu robustnosť je 8–17 fotiek s rôznym výrazom)."
    else:
        msg = f"**Profil `{pid}`: {n} fotiek.** Výborná sada — pri tréningu sa rovnomerne použije až 17 záberov."
    return files, msg


def undo_last_profile_photo(
    person_name: str | None,
    dataset_dir: str | Path,
    gallery_cache: dict,
    gallery_cache_file: str | Path,
) -> tuple[list[str], str, str]:
    pid = normalize_person_id(person_name)
    pdir = Path(dataset_dir) / pid
    files, _ = list_profile_photos(pid, dataset_dir)
    if not files:
        return [], f"**Profil `{pid}` nemá čo zmazať.**", "Žiadna fotka na odstránenie."
    latest = Path(files[-1]).resolve()
    if latest.parent == pdir.resolve() and latest.exists():
        latest.unlink()
    gallery_cache.clear()
    try:
        cf = Path(gallery_cache_file)
        if cf.exists():
            cf.unlink()
    except Exception:
        pass
    new_files, status_md = list_profile_photos(pid, dataset_dir)
    return new_files, status_md, f"Odstránená posledná fotka: `{latest.name}`"


def add_files_to_profile(
    file_objs,
    person_name: str | None,
    save_fn,
    dataset_dir: str | Path,
) -> tuple[list[str], str, str]:
    """Uloží viac obrázkov naraz (z `gr.File(file_count='multiple')`) do priečinka profilu."""
    pid = normalize_person_id(person_name)
    if not file_objs:
        files, md = list_profile_photos(pid, dataset_dir)
        return files, md, "Nie sú vybrané žiadne súbory."
    saved = 0
    failed = []
    items = file_objs if isinstance(file_objs, (list, tuple)) else [file_objs]
    for item in items:
        fpath = getattr(item, "name", None) or str(item)
        bgr = cv2.imread(fpath)
        if bgr is None:
            failed.append(f"{Path(fpath).name}: nečitateľný obrázok")
            continue
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        msg, _ = save_fn(rgb, pid)
        if isinstance(msg, str) and (msg.startswith("Chyba") or msg.startswith("Vyber") or msg.startswith("Žiadny")):
            failed.append(f"{Path(fpath).name}: {msg}")
        else:
            saved += 1
    files, md = list_profile_photos(pid, dataset_dir)
    summary = f"Uložených {saved}/{len(items)} fotiek do `{pid}`."
    if failed:
        summary += " Preskočené: " + "; ".join(failed[:3]) + ("..." if len(failed) > 3 else "")
    return files, md, summary


def get_calib_status_text() -> str:
    po = reload_printer_calibration()
    if po is None:
        return (
            "**Stav kalibrácie tlačiarne:** Predvolená továrenská krivka (nevykalibrovaná).\n"
            "Ak používaš inú tlačiareň alebo papier, vytlač kalibračný hárok a odfoť ho nižšie."
        )
    diag = np.diag(np.array(po.get("affine_matrix_3x3", np.eye(3))))
    return (
        "**Stav kalibrácie tlačiarne:** Aktívna (`printer_only`, bielo-normalizovaná bez viazania na kameru)\n"
        f"- Čierny bod (`black_floor_m11`): `{po.get('black_floor_m11')}`\n"
        f"- Zachovanie sýtosti (`chroma_scale`): `{po.get('chroma_scale')}`\n"
        f"- RGB zisk matice: `({diag[0]:.3f}, {diag[1]:.3f}, {diag[2]:.3f})` | Fit `RMSE`: `{po.get('rmse_after_fit_01')}`"
    )


def app_generate_calib_sheet() -> tuple[str | None, str | None, str]:
    png_p, pdf_p = generate_calibration_target()
    msg = (
        f"Kalibračný A4 terč vygenerovaný (`300 DPI`). Vytlač PDF v **100 % mierke** bez Fit-to-page, "
        "odfoť všetky 4 rohové značky bez odlesku a nahraj fotku vpravo."
    )
    return str(png_p), str(pdf_p), msg


def app_fit_printer_calib(photo_img) -> tuple[str, str]:
    if photo_img is None:
        return get_calib_status_text(), "Najprv odfoť alebo nahraj fotku vytlačeného kalibračného terča."
    try:
        if isinstance(photo_img, np.ndarray):
            pil = Image.fromarray(photo_img.astype(np.uint8)).convert("RGB")
        elif isinstance(photo_img, Image.Image):
            pil = photo_img.convert("RGB")
        else:
            pil = Image.open(photo_img).convert("RGB")
        EVAL_CAPTURES_DIR.mkdir(parents=True, exist_ok=True)
        ts = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        cap_path = EVAL_CAPTURES_DIR / f"studio_calib_{ts}.jpg"
        pil.save(cap_path, quality=95)
        out = fit_from_photo(cap_path)
        reload_printer_calibration()
        po = out.get("printer_only", {})
        diag_msg = (
            f"Kalibrácia úspešne uložená (`{cap_path.name}`).\n"
            f"Celkové kamera+papier RMSE: {out.get('rmse_before_01')} -> {out.get('rmse_after_fit_01')}\n"
            f"Čistý printer_only model: black_floor={po.get('black_floor_m11')}, chroma_scale={po.get('chroma_scale')}, RMSE={po.get('rmse_after_fit_01')}"
        )
        return get_calib_status_text(), diag_msg
    except Exception as e:
        return get_calib_status_text(), f"Kalibrácia zlyhala: {e}\nTip: Skontroluj, či sú na fotke jasne viditeľné všetky 4 čierne rohové štvorce bez tieňa alebo orezania."


def app_reset_printer_calib() -> tuple[str, str]:
    if CALIB_JSON_PATH.exists():
        CALIB_JSON_PATH.unlink()
    reload_printer_calibration()
    return get_calib_status_text(), "Kalibrácia odstránená — používa sa predvolená krivka."


def _load_profile_tensors(
    pid: str,
    dataset_dir: Path,
    device: torch.device,
    max_imgs: int = 17,
) -> list[tuple[str, torch.Tensor, tuple]]:
    files, _ = list_profile_photos(pid, dataset_dir)
    if len(files) > max_imgs:
        idxs = np.linspace(0, len(files) - 1, max_imgs, dtype=int)
        files = [files[i] for i in idxs]
    valid = []
    for fp in files:
        im = Image.open(fp).convert("RGB")
        t = _FACE_TF(im).unsqueeze(0).to(device)
        try:
            lm = extract_landmarks(t)
        except Exception:
            lm = None
        if lm is not None:
            valid.append((fp, t, lm))
    return valid


def _build_auxiliary_tensors(
    exclude_pid: str,
    dataset_dir: Path,
    device: torch.device,
    limit: int = 4,
) -> list[torch.Tensor]:
    aux = []
    if not dataset_dir.is_dir():
        return aux
    for sub in sorted(dataset_dir.iterdir()):
        if not sub.is_dir() or sub.name == exclude_pid:
            continue
        files = sorted([p for p in sub.iterdir() if p.is_file() and p.suffix.lower() in _IMG_EXTS])
        if not files:
            continue
        im = Image.open(files[len(files) // 2]).convert("RGB")
        t = _FACE_TF(im).unsqueeze(0).to(device)
        try:
            if extract_landmarks(t) is not None:
                aux.append(t)
        except Exception:
            pass
        if len(aux) >= limit:
            break
    return aux


def _evaluate_studio_patches(
    patches: dict,
    items: list[tuple[str, torch.Tensor, tuple]],
    models_dict: dict,
    pad_detector,
    gallery_centroids: dict,
    dot_radius: float,
    dot_pattern: str,
    strip_w_scale: float,
    glabella_scale: float,
) -> tuple[dict, np.ndarray | None]:
    dev_p = {k: v.to(next(iter(patches.values())).device if patches else "cpu") for k, v in patches.items()}
    clean_sims = {m: [] for m in models_dict if models_dict[m] is not None}
    print_sims = {m: [] for m in clean_sims}
    pad_scores = []
    tiles = []
    has_calib = _load_printer_calibration() is not None

    with torch.no_grad():
        for idx, (_, img, lm) in enumerate(items):
            adv, mask, _ = apply_patch_set(
                dev_p, img, landmarks=lm,
                dot_radius=dot_radius, dot_pattern=dot_pattern,
                strip_w_scale=strip_w_scale, glabella_scale=glabella_scale,
            )
            if idx < min(4, len(items)):
                np_img = ((adv.squeeze(0) * 0.5 + 0.5).clamp(0, 1).permute(1, 2, 0).cpu().numpy() * 255.0).astype(np.uint8)
                tiles.append(cv2.resize(np_img, (224, 224), interpolation=cv2.INTER_CUBIC))
            if pad_detector is not None:
                pad_scores.append(float(pad_detector(adv).mean().item()))
            if has_calib:
                adv_ink = (1.0 - mask) * adv + mask * printer_inkjet_forward(adv)
                adv_ps = _camera_pipeline(adv_ink.contiguous())
            else:
                adv_ps = None

            for mname, mobj in models_dict.items():
                if mobj is None:
                    continue
                cvec = gallery_centroids.get(mname)
                if cvec is None:
                    continue
                emb = mobj(adv)
                clean_sims[mname].append(float(F.cosine_similarity(emb, cvec).mean().item()))
                if adv_ps is not None:
                    print_sims[mname].append(float(F.cosine_similarity(mobj(adv_ps), cvec).mean().item()))

    clean_mean = {m: float(np.mean(v)) for m, v in clean_sims.items() if v}
    clean_asr50 = {m: 100.0 * float(np.mean([x < 0.50 for x in v])) for m, v in clean_sims.items() if v}
    print_mean = {m: float(np.mean(v)) for m, v in print_sims.items() if v}
    agg = {
        "clean_mean": clean_mean,
        "clean_asr50": clean_asr50,
        "print_mean": print_mean,
        "mean_all_models_clean": float(np.mean(list(clean_mean.values()))) if clean_mean else 0.0,
        "worst_model_clean": max(clean_mean, key=clean_mean.get) if clean_mean else "N/A",
        "worst_sim_clean": max(clean_mean.values()) if clean_mean else 0.0,
        "pad_clean": float(np.mean(pad_scores)) if pad_scores else 1.0,
        "occ_pct": 0.0,
    }
    preview_rgb = np.concatenate(tiles, axis=1) if tiles else None
    return agg, preview_rgb


def run_personal_studio_training(
    person_name: str,
    dot_pattern_choice: str,
    size_preset: str,
    style_choice: str,
    arcface_boost: bool,
    use_hybrid_if_few: bool,
    num_iter: int,
    models_dict: dict,
    pad_detector,
    mtcnn,
    get_model_gallery_fn,
    dataset_dir: str | Path,
    device: torch.device,
    progress=gr.Progress(),
):
    pid = normalize_person_id(person_name)
    ddir = Path(dataset_dir)
    progress(0.05, desc=f"Načítavam fotky profilu {pid}...")
    valid_items = _load_profile_tensors(pid, ddir, device, max_imgs=17)
    if not valid_items:
        return None, None, None, f"Profil `{pid}` nemá žiadnu použiteľnú fotku s detegovanou tvárou."

    train_imgs = [t for _, t, _ in valid_items]
    hybrid_used = False
    if use_hybrid_if_few and len(train_imgs) < 3:
        aux_imgs = _build_auxiliary_tensors(pid, ddir, device, limit=4)
        if aux_imgs:
            # Pri 1–2 fotkách primiešame cudzie tváre, ale cieľové opakujeme 2x kvôli osobnému dôrazu
            train_imgs = train_imgs * 2 + aux_imgs
            hybrid_used = True

    # Vypočítame centroidy cieľovej osoby + nearest_orth impostorov pre všetky dostupné modely
    ens_models = {k: v for k, v in models_dict.items() if v is not None}
    g_cent = {}
    gal_by_model = {}
    for mname, mobj in ens_models.items():
        gal_m = get_model_gallery_fn(mobj, mname)
        gal_by_model[mname] = gal_m
        if pid in gal_m:
            v_self = gal_m[pid].to(device)
        else:
            with torch.no_grad():
                embs = [mobj(t) for _, t, _ in valid_items]
                v_self = F.normalize(torch.cat(embs, dim=0).mean(dim=0, keepdim=True), p=2, dim=1)
        g_cent[mname] = v_self
    imp_cent = select_impostor_centroids(g_cent, gal_by_model, exclude_id=pid, mode="nearest_orth")

    is_wide = "Wide" in str(size_preset)
    dot_radius = 6.4 if is_wide else 6.0
    strip_w_scale = 1.06 if is_wide else 1.00
    strip_style = "athlete_black" if "Čierna" in str(style_choice) else "rgb"
    glabella_scale = 0.80

    p_choice = str(dot_pattern_choice).lower()
    if "eye" in p_choice or "podoč" in p_choice or "podoc" in p_choice:
        if "brada" in p_choice or "3" in p_choice or "chin" in p_choice:
            eval_pattern = "eye_black_chin"
            train_modular = True
        else:
            eval_pattern = "eye_black"
            train_modular = False
    elif "4 nálepky" in p_choice:
        eval_pattern = "cheeks_chin_glabella"
        train_modular = True
    elif "3 nálepky" in p_choice:
        eval_pattern = "cheeks_chin"
        train_modular = True
    else:
        eval_pattern = "2_cheeks"
        train_modular = False

    if arcface_boost:
        arch_priors = {
            "FaceNet": 0.85,
            "FaceNet (CASIA)": 0.80,
            "ArcFace": 2.75,
            "ArcFace (R100-Glint360K)": 2.40,
            "AdaFace": 2.00,
            "BenchmarkCNN": 0.85,
            "BenchmarkCNN (Finetuned)": 1.25,
        }
        margin_low = {m: (0.06 if "ArcFace" in m else (0.08 if m == "AdaFace" else 0.16)) for m in ens_models}
    else:
        arch_priors = {
            "FaceNet": 1.00,
            "FaceNet (CASIA)": 0.95,
            "ArcFace": 1.85,
            "ArcFace (R100-Glint360K)": 1.65,
            "AdaFace": 1.45,
            "BenchmarkCNN": 1.00,
            "BenchmarkCNN (Finetuned)": 1.45,
        }
        margin_low = {m: 0.16 for m in ens_models}

    n_iters = int(num_iter)
    pad_w = 1.65 if pad_detector is not None else 0.0
    base_pattern = "eye_black" if "eye_black" in eval_pattern else "2_cheeks"

    progress(0.20, desc=f"Trénujem základ {base_pattern} ({len(train_imgs)} obrázkov, {n_iters} iterácií)...")
    _, _, info2 = ensemble_hybrid_patch_attack(
        models=ens_models,
        image=train_imgs[0],
        images=train_imgs,
        num_iter=n_iters,
        lr=0.11,
        eot=True,
        margin_low=margin_low,
        strip_style=strip_style,
        dot_radius=dot_radius,
        dot_pattern=base_pattern,
        strip_w_scale=strip_w_scale,
        nps_weight=0.004,
        tv_weight=0.011,
        naturalness_weight=0.003,
        reg_weight=0.0015,
        pad_model=pad_detector,
        pad_weight=pad_w,
        mtcnn=mtcnn,
        seed=42,
        grad_avg=True,
        momentum=0.90,
        input_diversity=True,
        feature_weight=0.55,
        feature_margin=0.45,
        update_rule="sign_adam",
        multiscale=True,
        ti_kernel=5,
        logo_mask=None,
        gallery_centroids=g_cent,
        arch_priors=arch_priors,
        impostor_centroids=imp_cent if imp_cent else None,
        impostor_weight=0.60,
        impostor_mode="nearest_orth",
        hard_pad_constraint=True,
        universal_eot=True,
        eot_batch=16,
        init_mode="illusion",
    )
    final_patches = {k: v.detach().cpu() for k, v in info2["patches"].items()}

    if train_modular:
        add_iters = max(75, int(round(n_iters * 0.85)))
        addon_desc = "brada + koreň nosa" if eval_pattern == "cheeks_chin_glabella" else "brada"
        progress(0.58, desc=f"Dotrénovávam modulárny doplnok ({addon_desc}, {add_iters} iterácií)...")
        _, _, info4 = ensemble_hybrid_patch_attack(
            models=ens_models,
            image=train_imgs[0],
            images=train_imgs,
            num_iter=add_iters,
            lr=0.11,
            eot=True,
            margin_low=margin_low,
            strip_style=strip_style,
            dot_radius=dot_radius,
            dot_pattern=eval_pattern,
            strip_w_scale=strip_w_scale,
            nps_weight=0.004,
            tv_weight=0.011,
            naturalness_weight=0.003,
            reg_weight=0.0015,
            pad_model=pad_detector,
            pad_weight=pad_w,
            mtcnn=mtcnn,
            seed=61,
            grad_avg=True,
            momentum=0.90,
            input_diversity=True,
            feature_weight=0.55,
            feature_margin=0.45,
            update_rule="sign_adam",
            multiscale=True,
            ti_kernel=5,
            logo_mask=None,
            gallery_centroids=g_cent,
            arch_priors=arch_priors,
            impostor_centroids=imp_cent if imp_cent else None,
            impostor_weight=0.60,
            impostor_mode="nearest_orth",
            hard_pad_constraint=True,
            universal_eot=True,
            eot_batch=16,
            init_mode="illusion",
            init_patches=final_patches,
            frozen_keys=("strip", "left_dot", "right_dot"),
            glabella_scale=glabella_scale,
        )
        final_patches = {k: v.detach().cpu() for k, v in info4["patches"].items()}

    progress(0.85, desc="Vyhodnocujem na tvárach profilu a generujem 300 DPI A4 PDF...")
    agg, preview_rgb = _evaluate_studio_patches(
        final_patches, valid_items, ens_models, pad_detector, g_cent,
        dot_radius, eval_pattern, strip_w_scale, glabella_scale,
    )

    sheet_pattern = eval_pattern if train_modular else base_pattern
    lm, mm, masks, geo = _canonical_print_payload(dot_radius, sheet_pattern, strip_w_scale, glabella_scale=glabella_scale)
    sheet_bgr = generate_printable_sheet(final_patches, mm_per_px=mm, landmarks=lm, masks=masks, geometry=geo, max_sets=2)
    badge_id = f"STUDIO-{pid[:8].upper()}"
    sheet_bgr = _stamp_sheet_id_badge(
        sheet_bgr, badge_id,
        {"agg": agg, "dot_pattern": sheet_pattern, "strip_style": strip_style, "dot_radius": dot_radius, "strip_w_scale": strip_w_scale},
    )
    ts = datetime.now().strftime("%Y-%m-%d_%H%M%S")
    stem = f"{ts}_A4_STUDIO_{pid}_300DPI"
    p_png, p_pdf = _save_png_and_pdf(sheet_bgr, stem)
    sheet_rgb = cv2.cvtColor(sheet_bgr, cv2.COLOR_BGR2RGB)

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    torch.save({"patches": final_patches, "person_id": pid, "eval_pattern": eval_pattern, "dot_radius": dot_radius, "strip_w_scale": strip_w_scale, "glabella_scale": glabella_scale}, RESULTS_DIR / f"studio_{pid}_latest.pt")

    calib_active = _load_printer_calibration() is not None
    lines = [
        f"Profil: {pid} | Použité vlastné fotky: {len(valid_items)}" + (" (+ 4 cudzie tváre pre hybridnú regularizáciu)" if hybrid_used else ""),
        f"Konfigurácia: {strip_style} | {size_preset} | Cielený vzor: {eval_pattern} (tlačí sa modulárna sada {sheet_pattern})",
        f"Kalibrácia tlačiarne v EoT: {'ÁNO (printer_only JSON)' if calib_active else 'Predvolená'} | ArcFace boost: {'ÁNO (2.65)' if arcface_boost else 'Štandard (1.85)'}",
        f"Priemerná podobnosť (Clean): {agg['mean_all_models_clean']:.4f} | Najhorší model: {agg['worst_model_clean']} ({agg['worst_sim_clean']:.4f}) | PAD Live: {agg['pad_clean']*100:.1f}%",
        "Modely (Clean / ASR@0.5" + (" / PrintSim" if calib_active else "") + "):",
    ]
    for mname, val in agg["clean_mean"].items():
        asr = agg["clean_asr50"].get(mname, 0.0)
        ps_txt = f" / PrintSim={agg['print_mean'][mname]:.3f}" if calib_active and mname in agg["print_mean"] else ""
        lines.append(f"  - {mname}: {val:.4f} (ASR@0.5: {asr:.0f}%{ps_txt})")
    lines.append(f"A4 PDF na tlač (100 % mierka): {p_pdf}")
    progress(1.0, desc="Hotovo!")
    return preview_rgb, sheet_rgb, str(p_pdf), "\n".join(lines)
