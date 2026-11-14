# Výsledky iteratívneho orchestrátora (3D geometria + 6-modelové prelomenie + Frontal 2-Cheeks Stealth Pareto)

Všetky zmeny geometrie sú 100 % všeobecné (MediaPipe FaceMesh + univerzálna mierka `IPD = 63.0 mm`), overené naprieč všetkými 5 identitami v `data/custom_dataset/` (`train` vs `unseen_test` + simulácia pitch náklonu `±5°` a zmeny umiestnenia `±1.2 px`).

## 1. Fáza 1: Vizuálna verifikácia všeobecnej 3D geometrie nosa
- Porovnávacia mriežka (všetkých 5 identít + reálne fotky s nalepenou páskou): `results/2026-11-14_phase1_3d_nose_fit_comparison.png`

## 2. Fáza 2: Sweep pokrytia (Full-Yaw dataset — nájdenie oklúznej hranice)
| Konfigurácia | Zóny | Occ % | FaceNet | FN (CASIA) | ArcFace | AdaFace | BenchCNN | BenchFT | Worst Clean | Webcam Worst | PAD Clean |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| K1_3d_2cheeks_rgb | 2_cheeks | 4.6% | 0.506 | 0.464 | 0.555 | 0.510 | 0.474 | 0.474 | ArcFace (0.555) | ArcFace (0.524) | 61.2% |
| K2_3d_3dots_rgb | cheeks_chin | 5.5% | 0.525 | 0.443 | 0.536 | 0.494 | 0.452 | 0.452 | ArcFace (0.536) | FaceNet (0.510) | 71.7% |
| K3_3d_4zones_rgb | cheeks_chin_glabella | 7.1% | 0.464 | 0.406 | 0.512 | 0.460 | 0.413 | 0.413 | ArcFace (0.512) | ArcFace (0.480) | 73.2% |
| Iter3_bottleneck_tuned | cheeks_chin_glabella | 8.6% | 0.440 | 0.388 | 0.497 | 0.441 | 0.403 | 0.403 | ArcFace (0.497) | ArcFace (0.472) | 75.6% |
| K4_universal_multi_id | cheeks_chin_glabella | 8.6% | 0.463 | 0.447 | 0.477 | 0.417 | 0.445 | 0.445 | ArcFace (0.477) | ArcFace (0.450) | 76.1% |

## 2b. Fáza 2b: Frontal Acceptance Cone (`|yaw| <= 0.22 rad`, `44 <= cx <= 68`, high PAD) — `2_cheeks` (1:1 vs Wide)
| Konfigurácia | Zóny | Veľkosť | Occ % | FaceNet | FN (CASIA) | ArcFace | AdaFace | BenchCNN | BenchFT | Worst Clean | Webcam Worst | PAD Clean |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| K1_frontal_2cheeks_real1to1 | 2_cheeks | r=5.8, w=1.15 | 4.6% | 0.451 | 0.474 | 0.582 | 0.563 | 0.508 | 0.508 | ArcFace (0.582) | ArcFace (0.555) | 81.8% |
| K1_frontal_2cheeks_max | 2_cheeks | r=6.8, w=1.28 | 5.9% | 0.468 | 0.417 | 0.589 | 0.567 | 0.484 | 0.484 | ArcFace (0.589) | ArcFace (0.569) | 81.0% |
| Tier_A_MaxBreak_2Cheeks_Wide_perID | 2_cheeks | r=6.8, w=1.28 | 5.9% | 0.410 | 0.430 | 0.586 | 0.561 | 0.482 | 0.482 | ArcFace (0.586) | ArcFace (0.559) | 84.1% |
| Tier_A_MaxBreak_2Cheeks_Wide_universal | 2_cheeks | r=6.8, w=1.28 | 5.9% | 0.458 | 0.456 | 0.601 | 0.593 | 0.536 | 0.536 | ArcFace (0.601) | ArcFace (0.576) | 78.1% |

## 3. Fáza 3: Stealth Pareto rebríček `2_cheeks` (Frontal Acceptance Cone — Unseen Test naprieč 5 identitami)
| Režim & Tier | Styl | Logo | FaceNet | FN (CASIA) | ArcFace | AdaFace | BenchCNN | BenchFT | Mean Clean | Worst Clean | Webcam Worst | PAD Clean |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Tier_A_MaxBreak_RGB_perID | rgb | chevron_stars | 0.431 | 0.478 | 0.585 | 0.562 | 0.519 | 0.519 | 0.516 | ArcFace (0.585) | ArcFace (0.558) | 82.5% |
| Tier_B_Carbon_Chevron_perID | pro_carbon_logo | chevron_stars | 0.592 | 0.503 | 0.611 | 0.572 | 0.531 | 0.531 | 0.557 | ArcFace (0.611) | FaceNet (0.581) | 76.5% |
| Tier_C_Matte_Black_perID | athlete_black | none | 0.545 | 0.476 | 0.603 | 0.564 | 0.532 | 0.532 | 0.542 | ArcFace (0.603) | ArcFace (0.568) | 72.4% |
| Tier_D_Skin_Stealth_perID | tan_fabric | cross | 0.456 | 0.500 | 0.600 | 0.569 | 0.555 | 0.555 | 0.539 | ArcFace (0.600) | ArcFace (0.571) | 80.6% |
| Tier_A_MaxBreak_RGB_universal | rgb | chevron_stars | 0.566 | 0.508 | 0.617 | 0.602 | 0.573 | 0.573 | 0.573 | ArcFace (0.617) | ArcFace (0.590) | 79.3% |
| Tier_B_Carbon_Chevron_universal | pro_carbon_logo | chevron_stars | 0.569 | 0.491 | 0.580 | 0.550 | 0.544 | 0.544 | 0.546 | ArcFace (0.580) | FaceNet (0.570) | 73.5% |
| Tier_C_Matte_Black_universal | athlete_black | none | 0.582 | 0.485 | 0.590 | 0.571 | 0.554 | 0.554 | 0.556 | ArcFace (0.590) | FaceNet (0.577) | 72.7% |
| Tier_D_Skin_Stealth_universal | tan_fabric | cross | 0.531 | 0.551 | 0.631 | 0.612 | 0.607 | 0.607 | 0.590 | ArcFace (0.631) | ArcFace (0.600) | 77.5% |

## 4. Rozpad po identitách (Univerzálne patche – Tier A & Tier B na nevidenej test sade)

### Tier_A_MaxBreak_RGB_universal
| Identita | FaceNet | FN (CASIA) | ArcFace | AdaFace | BenchCNN | BenchFT | PAD Clean | Webcam Worst |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| alvaro_uribe | 0.519 | 0.245 | 0.576 | 0.566 | 0.557 | 0.557 | 84.5% | ArcFace (0.565) |
| brandajsky_peter | 0.582 | 0.536 | 0.617 | 0.629 | 0.512 | 0.512 | 75.5% | AdaFace (0.608) |
| david_beckham | 0.477 | 0.357 | 0.595 | 0.576 | 0.504 | 0.504 | 81.2% | ArcFace (0.553) |
| kofi_annan | 0.697 | 0.786 | 0.595 | 0.628 | 0.690 | 0.690 | 69.4% | FaceNet (CASIA) (0.777) |
| silvio_berlusconi | 0.554 | 0.615 | 0.703 | 0.609 | 0.600 | 0.600 | 86.1% | ArcFace (0.677) |

### Tier_B_Carbon_Chevron_universal
| Identita | FaceNet | FN (CASIA) | ArcFace | AdaFace | BenchCNN | BenchFT | PAD Clean | Webcam Worst |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| alvaro_uribe | 0.514 | 0.257 | 0.546 | 0.480 | 0.495 | 0.495 | 83.0% | FaceNet (0.518) |
| brandajsky_peter | 0.459 | 0.551 | 0.559 | 0.543 | 0.502 | 0.502 | 75.5% | ArcFace (0.524) |
| david_beckham | 0.549 | 0.391 | 0.565 | 0.502 | 0.497 | 0.497 | 68.2% | ArcFace (0.527) |
| kofi_annan | 0.647 | 0.652 | 0.576 | 0.605 | 0.645 | 0.645 | 62.2% | FaceNet (0.661) |
| silvio_berlusconi | 0.678 | 0.604 | 0.655 | 0.619 | 0.583 | 0.583 | 78.8% | FaceNet (0.701) |

## 5. Vyexportované tlačové A4 hárky (300 DPI)
- `printable_sheets/2026-11-14_A4_TIER_A_MAX_BREAK_RGB_300DPI.png` | `printable_sheets/2026-11-14_A4_TIER_A_MAX_BREAK_RGB_300DPI.pdf`
- `printable_sheets/2026-11-14_A4_TIER_B_CARBON_CHEVRON_300DPI.png` | `printable_sheets/2026-11-14_A4_TIER_B_CARBON_CHEVRON_300DPI.pdf`
- `printable_sheets/2026-11-14_A4_TIER_C_MATTE_BLACK_300DPI.png` | `printable_sheets/2026-11-14_A4_TIER_C_MATTE_BLACK_300DPI.pdf`
- `printable_sheets/2026-11-14_A4_TIER_D_SKIN_STEALTH_300DPI.png` | `printable_sheets/2026-11-14_A4_TIER_D_SKIN_STEALTH_300DPI.pdf`
- `printable_sheets/2026-11-14_A4_KOMBINOVANY_VSETKY_4_TIERY_300DPI.png` | `printable_sheets/2026-11-14_A4_KOMBINOVANY_VSETKY_4_TIERY_300DPI.pdf`
- `printable_sheets/2026-11-14_A4_TIER_A_WIDE_2CHEEKS_300DPI.png` | `printable_sheets/2026-11-14_A4_TIER_A_WIDE_2CHEEKS_300DPI.pdf`