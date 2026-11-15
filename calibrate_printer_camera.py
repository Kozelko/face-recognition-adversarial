#!/usr/bin/env python3
"""
Kalibrácia tlačiarne Canon TS3450 + kamery pre BioMesh-SpecPatch EoT (_camera_pipeline).

Použitie:
  1) Vygenerovať A4 300 DPI kalibračný terč:
       python calibrate_printer_camera.py --generate
     -> uloží `printable_sheets/2026-11-15_A4_COLOR_CALIBRATION_300DPI.png` a `.pdf`.

  2) Vytlačiť (100% mierka, bez prispôsobenia okrajov), odfotiť terč bežnou kamerou
     a fitnúť presné parametre transformácie farieb/jasu/čiernej:
       python calibrate_printer_camera.py --fit cesta/k/fotke.jpg
     -> vypočíta `black_floor`, `white_ceil`, `chroma_scale`, `cool_lift` a 3x3 farebnú
        maticu + uloží JSON do `results/printer_camera_calibration.json`.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent
SHEETS_DIR = ROOT / "printable_sheets"
RESULTS_DIR = ROOT / "results"
TARGET_JSON = RESULTS_DIR / "printer_camera_calibration.json"

DPI = 300
MM_TO_PX = DPI / 25.4

# 24 kalibračných políčok (6 stĺpcov x 4 riadky), uloženie [R, G, B] v rozsahu 0..255
CALIB_PATCHES_U8 = np.array([
    # Riadok 0: Tmavá škála + čierny bod (kľúčové pre tlač na papier)
    [0, 0, 0], [18, 18, 22], [38, 38, 42], [68, 68, 72], [115, 115, 120], [175, 175, 178],
    # Riadok 1: Svetlá škála + biela + telové tóny
    [225, 225, 225], [255, 255, 255], [214, 175, 148], [180, 134, 106], [138, 96, 74], [92, 62, 48],
    # Riadok 2: Základné RGB + CMY kanály (tlačový gamut)
    [235, 30, 30], [30, 200, 45], [35, 70, 235], [25, 205, 215], [215, 45, 200], [238, 215, 30],
    # Riadok 3: Vysokokontrastné adversariálne / ilúzne tóny
    [15, 55, 145], [160, 35, 30], [25, 115, 85], [210, 120, 35], [90, 40, 155], [40, 145, 220],
], dtype=np.uint8)

COLS, ROWS = 6, 4
CARD_W_MM, CARD_H_MM = 150.0, 105.0
OUTER_MARGIN_MM = 14.0
PATCH_GAP_MM = 4.0


def generate_calibration_target() -> tuple[Path, Path]:
    SHEETS_DIR.mkdir(parents=True, exist_ok=True)
    sheet_w = int(round(210.0 * MM_TO_PX))
    sheet_h = int(round(297.0 * MM_TO_PX))
    sheet = np.full((sheet_h, sheet_w, 3), 255, dtype=np.uint8)

    card_w = int(round(CARD_W_MM * MM_TO_PX))
    card_h = int(round(CARD_H_MM * MM_TO_PX))
    ox = (sheet_w - card_w) // 2
    oy = 260

    # Tenký rezací rámček + biele vnútro karty
    cv2.rectangle(sheet, (ox, oy), (ox + card_w, oy + card_h), (190, 190, 190), 2)

    # 4 čierne štvorcové rohové značky s vnútorným bielym štvorcom pre automatickú detekciu
    m_px = int(round(8.0 * MM_TO_PX))
    in_off = int(round(2.3 * MM_TO_PX))
    pad_c = int(round(3.5 * MM_TO_PX))
    corners = [
        (ox + pad_c, oy + pad_c),
        (ox + card_w - pad_c - m_px, oy + pad_c),
        (ox + card_w - pad_c - m_px, oy + card_h - pad_c - m_px),
        (ox + pad_c, oy + card_h - pad_c - m_px),
    ]
    for cx, cy in corners:
        cv2.rectangle(sheet, (cx, cy), (cx + m_px, cy + m_px), (0, 0, 0), -1)
        cv2.rectangle(sheet, (cx + in_off, cy + in_off), (cx + m_px - in_off, cy + m_px - in_off), (255, 255, 255), -1)
        cv2.rectangle(sheet, (cx + in_off * 2, cy + in_off * 2), (cx + m_px - in_off * 2, cy + m_px - in_off * 2), (0, 0, 0), -1)

    # Mriežka 6x4 farebných políčok vo vnútri fiducialov
    gx0 = ox + int(round(OUTER_MARGIN_MM * MM_TO_PX))
    gy0 = oy + int(round(OUTER_MARGIN_MM * MM_TO_PX))
    gw = card_w - 2 * int(round(OUTER_MARGIN_MM * MM_TO_PX))
    gh = card_h - 2 * int(round(OUTER_MARGIN_MM * MM_TO_PX))
    gap = int(round(PATCH_GAP_MM * MM_TO_PX))
    pw = (gw - (COLS - 1) * gap) // COLS
    ph = (gh - (ROWS - 1) * gap) // ROWS

    for idx, rgb in enumerate(CALIB_PATCHES_U8):
        r, c = divmod(idx, COLS)
        x1 = gx0 + c * (pw + gap)
        y1 = gy0 + r * (ph + gap)
        cv2.rectangle(sheet, (x1, y1), (x1 + pw, y1 + ph), tuple(int(v) for v in rgb), -1)
        # Tenký neutrálny okraj okolo bielych/svetlých políčok pre viditeľnosť
        if float(rgb.mean()) > 210:
            cv2.rectangle(sheet, (x1, y1), (x1 + pw, y1 + ph), (210, 210, 210), 1)

    cv2.putText(sheet, "BioMesh-SpecPatch Kalibracny Terc (Canon TS3450 + Kamera) | Tlac: 100% mierka",
                (ox, oy - 70), cv2.FONT_HERSHEY_SIMPLEX, 0.72, (20, 20, 20), 2, cv2.LINE_AA)
    cv2.putText(sheet, "Navod: Vytlac bez zmensenia, odfot v beznom svetle tak, aby boli vidiet vsetky 4 rohove znacky.",
                (ox, oy - 28), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (70, 70, 70), 1, cv2.LINE_AA)

    # 50 mm kontrolné meradlo
    bx, by = ox, oy + card_h + 70
    bl = int(round(50.0 * MM_TO_PX))
    cv2.line(sheet, (bx, by), (bx + bl, by), (0, 0, 0), 3)
    cv2.line(sheet, (bx, by - 12), (bx, by + 12), (0, 0, 0), 3)
    cv2.line(sheet, (bx + bl, by - 12), (bx + bl, by + 12), (0, 0, 0), 3)
    cv2.putText(sheet, "50.0 mm", (bx + bl + 20, by + 8), cv2.FONT_HERSHEY_SIMPLEX, 0.60, (0, 0, 0), 2, cv2.LINE_AA)

    png_path = SHEETS_DIR / "2026-11-15_A4_COLOR_CALIBRATION_300DPI.png"
    pdf_path = SHEETS_DIR / "2026-11-15_A4_COLOR_CALIBRATION_300DPI.pdf"
    pil_img = Image.fromarray(sheet)
    pil_img.save(png_path, dpi=(DPI, DPI))
    pil_img.save(pdf_path, "PDF", resolution=float(DPI))
    print(f"[calib] Vygenerované:\n  PNG: {png_path}\n  PDF: {pdf_path}")
    return png_path, pdf_path


def _find_4_fiducials(gray: np.ndarray) -> np.ndarray:
    """Nájde stredy 4 vnorene koncentrických štvorcových značiek (TL, TR, BR, BL)."""
    edges = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 41, 9)
    contours, hierarchy = cv2.findContours(edges, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)
    if hierarchy is None:
        raise RuntimeError("Nenašli sa žiadne kontúry rohových značiek.")
    hier = hierarchy[0]
    candidates = []
    min_area = (gray.shape[0] * gray.shape[1]) * 0.00015
    max_area = (gray.shape[0] * gray.shape[1]) * 0.05
    for i, c in enumerate(contours):
        # Vnorená hierarchia: parent má dieťa a dieťa má vnúča
        child = hier[i][2]
        if child < 0 or hier[child][2] < 0:
            continue
        area = cv2.contourArea(c)
        if area < min_area or area > max_area:
            continue
        peri = cv2.arcLength(c, True)
        approx = cv2.approxPolyDP(c, 0.04 * peri, True)
        if len(approx) != 4:
            continue
        x, y, w, h = cv2.boundingRect(approx)
        ar = w / max(1.0, float(h))
        if 0.72 <= ar <= 1.38:
            M = cv2.moments(c)
            if M["m00"] > 1e-3:
                candidates.append((M["m10"] / M["m00"], M["m01"] / M["m00"], area))

    if len(candidates) < 4:
        raise RuntimeError(
            f"Detegovaných iba {len(candidates)} rohových značiek (potrebné 4). "
            "Skús odfotiť terč tak, aby bol celý ostro v zábere."
        )

    pts = np.array([[x, y] for x, y, _ in candidates], dtype=np.float32)
    # Zoskup blízke duplikáty a vyber 4 extrémne rohy (TL, TR, BR, BL)
    s = pts.sum(axis=1)
    d = np.diff(pts, axis=1).ravel()
    tl = pts[int(np.argmin(s))]
    br = pts[int(np.argmax(s))]
    tr = pts[int(np.argmin(d))]
    bl = pts[int(np.argmax(d))]
    return np.stack([tl, tr, br, bl], axis=0)


def fit_from_photo(photo_path: Path) -> dict:
    bgr = cv2.imread(str(photo_path))
    if bgr is None:
        raise FileNotFoundError(f"Nepodarilo sa načítať fotku: {photo_path}")
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)

    src_pts = _find_4_fiducials(gray)

    # Cieľová geometria medzi stredmi 4 rohových fiducialov v px pri 300 DPI
    card_w = int(round(CARD_W_MM * MM_TO_PX))
    card_h = int(round(CARD_H_MM * MM_TO_PX))
    m_px = int(round(8.0 * MM_TO_PX))
    pad_c = int(round(3.5 * MM_TO_PX))
    dst_pts = np.array([
        [pad_c + m_px * 0.5, pad_c + m_px * 0.5],
        [card_w - pad_c - m_px * 0.5, pad_c + m_px * 0.5],
        [card_w - pad_c - m_px * 0.5, card_h - pad_c - m_px * 0.5],
        [pad_c + m_px * 0.5, card_h - pad_c - m_px * 0.5],
    ], dtype=np.float32)

    H = cv2.getPerspectiveTransform(src_pts, dst_pts)
    warped = cv2.warpPerspective(rgb, H, (card_w, card_h), flags=cv2.INTER_LINEAR)

    gx0 = int(round(OUTER_MARGIN_MM * MM_TO_PX))
    gy0 = int(round(OUTER_MARGIN_MM * MM_TO_PX))
    gw = card_w - 2 * gx0
    gh = card_h - 2 * gy0
    gap = int(round(PATCH_GAP_MM * MM_TO_PX))
    pw = (gw - (COLS - 1) * gap) // COLS
    ph = (gh - (ROWS - 1) * gap) // ROWS

    obs_01 = []
    for idx in range(len(CALIB_PATCHES_U8)):
        r, c = divmod(idx, COLS)
        x1 = gx0 + c * (pw + gap)
        y1 = gy0 + r * (ph + gap)
        mx, my = int(pw * 0.25), int(ph * 0.25)
        crop = warped[y1 + my:y1 + ph - my, x1 + mx:x1 + pw - mx].astype(np.float32) / 255.0
        obs_01.append(np.median(crop.reshape(-1, 3), axis=0))

    obs_01 = np.array(obs_01, dtype=np.float32)
    ref_01 = CALIB_PATCHES_U8.astype(np.float32) / 255.0

    # Konverzia na rozsah [-1, 1] ako v _camera_pipeline
    obs_m11 = obs_01 * 2.0 - 1.0
    ref_m11 = ref_01 * 2.0 - 1.0

    # 1. Black floor & White ceil z prvého čierneho a bieleho políčka
    black_m11 = obs_m11[0]
    white_m11 = obs_m11[7]
    black_floor_mean = float(black_m11.mean())
    white_ceil_mean = float(white_m11.mean())
    cool_lift_rgb = (black_m11 - float(black_m11.min())).tolist()

    # 2. Chroma scale ratio na farebných políčkach (riadky 2-3)
    ref_luma = 0.299 * ref_m11[:, 0] + 0.587 * ref_m11[:, 1] + 0.114 * ref_m11[:, 2]
    obs_luma = 0.299 * obs_m11[:, 0] + 0.587 * obs_m11[:, 1] + 0.114 * obs_m11[:, 2]
    ref_chr = np.linalg.norm(ref_m11[12:] - ref_luma[12:, None], axis=1)
    obs_chr = np.linalg.norm(obs_m11[12:] - obs_luma[12:, None], axis=1)
    chroma_scale = float(np.median(obs_chr / np.maximum(ref_chr, 1e-4)))

    # 3. Afinná 3x4 color matica (obs_m11 ≈ ref_m11 @ W + b)
    X = np.hstack([ref_m11, np.ones((len(ref_m11), 1), dtype=np.float32)])
    coef, _, _, _ = np.linalg.lstsq(X, obs_m11, rcond=None)
    mat_3x3 = coef[:3, :].T
    bias_3 = coef[3, :]
    pred_m11 = ref_m11 @ mat_3x3.T + bias_3
    rmse_raw = float(np.sqrt(np.mean((obs_01 - ref_01) ** 2)))
    rmse_fit = float(np.sqrt(np.mean(((pred_m11 * 0.5 + 0.5) - obs_01) ** 2)))

    # 4. Printer-only model (normalizovaný voči bielemu papieru obs_01[7],
    #    odfiltruje expozíciu a vyváženie bielej konkrétnej webkamery/osvetlenia)
    white_01 = np.maximum(obs_01[7], 1e-3)
    obs_ink_01 = np.clip(obs_01 / white_01[None, :], 0.0, 1.0)
    obs_ink_m11 = obs_ink_01 * 2.0 - 1.0
    ink_black_m11 = float(obs_ink_m11[0].mean())
    ink_luma = 0.299 * obs_ink_m11[:, 0] + 0.587 * obs_ink_m11[:, 1] + 0.114 * obs_ink_m11[:, 2]
    ink_chr = np.linalg.norm(obs_ink_m11[12:] - ink_luma[12:, None], axis=1)
    ink_chroma_scale = float(np.median(ink_chr / np.maximum(ref_chr, 1e-4)))

    coef_ink, _, _, _ = np.linalg.lstsq(X, obs_ink_m11, rcond=None)
    ink_mat_3x3 = coef_ink[:3, :].T
    ink_bias_3 = coef_ink[3, :]
    pred_ink_m11 = np.clip(ref_m11 @ ink_mat_3x3.T + ink_bias_3, -1.0, 1.0)
    ink_rmse_raw = float(np.sqrt(np.mean((obs_ink_01 - ref_01) ** 2)))
    ink_rmse_fit = float(np.sqrt(np.mean(((pred_ink_m11 * 0.5 + 0.5) - obs_ink_01) ** 2)))

    out = {
        "photo": str(photo_path),
        "black_floor_m11": round(black_floor_mean, 4),
        "white_ceil_m11": round(white_ceil_mean, 4),
        "cool_lift_rgb": [round(float(v), 4) for v in cool_lift_rgb],
        "chroma_scale": round(chroma_scale, 4),
        "affine_matrix_3x3": np.round(mat_3x3, 4).tolist(),
        "affine_bias": np.round(bias_3, 4).tolist(),
        "rmse_before_01": round(rmse_raw, 4),
        "rmse_after_fit_01": round(rmse_fit, 4),
        "printer_only": {
            "note": "Normalizované voči bielemu papieru — čisto Canon TS3450 atrament/papier bez kamery a svetla",
            "black_floor_m11": round(ink_black_m11, 4),
            "chroma_scale": round(ink_chroma_scale, 4),
            "affine_matrix_3x3": np.round(ink_mat_3x3, 4).tolist(),
            "affine_bias": np.round(ink_bias_3, 4).tolist(),
            "rmse_before_01": round(ink_rmse_raw, 4),
            "rmse_after_fit_01": round(ink_rmse_fit, 4),
        },
    }
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    TARGET_JSON.write_text(json.dumps(out, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(out, indent=2, ensure_ascii=False))
    print(f"[calib] Uložené do {TARGET_JSON}")
    return out


def main():
    ap = argparse.ArgumentParser(description="Canon TS3450 + kamera kalibrácia")
    ap.add_argument("--generate", action="store_true", help="Vygenerovať 300 DPI A4 kalibračný terč")
    ap.add_argument("--fit", type=str, default=None, help="Cesta k fotke vytlačeného terča pre fit parametrov")
    args = ap.parse_args()
    if args.generate or not args.fit:
        generate_calibration_target()
    if args.fit:
        fit_from_photo(Path(args.fit))


if __name__ == "__main__":
    main()
