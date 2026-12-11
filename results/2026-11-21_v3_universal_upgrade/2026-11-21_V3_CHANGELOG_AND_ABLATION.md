# BioMesh-SpecPatch v3 — Changelog a Kroková Ablácia Univerzálnych Vylepšení

## Princíp univerzálnosti (Camera-Agnostic Rule)
- **ZÁMERNE VYNECHANÉ (Bod 1: Camera-in-the-Loop fit na konkrétnu webkameru):** Útok NIE JE prispôsobený optike ani farbám konkrétnej používateľskej webkamery. Používa výlučne `printer_only` gamut tlačiarne Canon TS3450 (aby farby vytlačeného papiera zodpovedali predpokladu) a širokú kamerovo-nezávislú EoT náhodnosť naprieč webkamerami, smartfónmi a CCTV.
- **Osobný tréning s nulovým únikom `TEST6`:** Rovnakých 6 neviditeľných čelných snímok `TEST6` ako vo v2; rozšírená tréningová sada `TRAIN20` obsahuje len neprekrývajúce sa snímky `brandajsky_peter` s `|yaw| <= 0.25`.

## Zmeny v3 oproti v2 (krok za krokom)
1. **`S1_Larger_62x15`:** Obnovené realistické športové rozmery (`62.0 × 20.5 mm` nosová páska, `15.0 mm` lícne bodky, `r=6.0, w=1.00`).
2. **`S2_NearestImpostor_LFW`:** Nahradený najvzdialenejší galérijný impostor (`farthest`) za **najbližšieho cudzieho impostora (`nearest_orth` s `cos < 0.38`)** z 300-identitnej LFW banky zortogonalizovaného proti vlastnému embeddingu (kratšia uhlová dráha pod prah `0.50`).
3. **`S3_UniversalEoT_AntiOverfit`:** Rozšírený kamerovo-agnostický EoT (`±2.4 px` MTCNN alignment jitter, `±2.4°` roll, gama `[0.86, 1.16]`, HDR sharpen vs. blur, teplý/studený WB `±6.5 %`, JPEG `68–95`), zjemnenie spektrálnej pyramídy (`sigma=0.48`), `tv_weight=0.009` a `TRAIN20` snímok.
4. **`S4_HardPAD`:** Tvrdá exponenciálna/kvadratická PAD penalizácia pod `0.70` + oddelený PAD gradient v GA smere.
5. **`S5_V3_Full_2ch`:** Pridaný nezávislý druhý ArcFace surrogate **`ArcFace (R100-Glint360K)`** do tréningového ensemble (meraný aj ako black-box na `S0–S4`).
6. **`S6_V3_Full_3ch_Chin`:** Modulárne rozšírenie základu `S5` o bradovú bodku (90 zamrazených + 55 spoločných krokov).
7. **`S7_V3_EyeBlack_2ch` & `S8_V3_EyeBlack_3ch_Chin`:** Nová geometria podočných športových pásikov **Eye-Black** (`25.0 × 9.5 mm`) ukotvených na infraorbitálnej kosti (`pts[117..119]` / `pts[346..348]`, bezpečná medzera pod dolným viečkom `pts[145]`/`pts[374]`).

## Kroková Ablačná Tabuľka (`TEST6` unseen)
| Krok | Occ % | Clean Mean | PrintSim Mean | ArcFace Clean / Print (ASR) | R100 Clean (WB/BB) | AdaFace Clean (ASR) | FaceNet Clean | PAD Clean | Multi-Cam Mean (Web / Phone / CCTV) |
|---|---:|---:|---:|---|---:|---|---|---:|---|
| `S0_V2_Baseline_Compact` | 2.91% | **0.5150** | **0.5267** | 0.6059 / 0.6073 (0%) | 0.6081 (BB) | 0.4854 (50%) | 0.4873 | **27.2%** | 0.497 / 0.519 / 0.486 |
| `S1_Larger_62x15` | 3.50% | **0.4966** | **0.5078** | 0.5788 / 0.5805 (6%) | 0.6020 (BB) | 0.4521 (83%) | 0.4811 | **31.7%** | 0.478 / 0.500 / 0.469 |
| `S2_NearestImpostor_LFW` | 3.50% | **0.5005** | **0.5077** | 0.5837 / 0.5811 (0%) | 0.6008 (BB) | 0.4510 (83%) | 0.4842 | **33.3%** | 0.478 / 0.505 / 0.467 |
| `S3_UniversalEoT_AntiOverfit` | 3.50% | **0.4986** | **0.5035** | 0.5992 / 0.5921 (0%) | 0.6250 (BB) | 0.4642 (83%) | 0.4798 | **31.9%** | 0.478 / 0.504 / 0.461 |
| `S4_HardPAD` | 3.50% | **0.4939** | **0.5003** | 0.5949 / 0.5866 (0%) | 0.6070 (BB) | 0.4534 (83%) | 0.4695 | **33.9%** | 0.477 / 0.499 / 0.461 |
| `S5_V3_Full_2ch` | 3.50% | **0.4720** | **0.4971** | 0.5734 / 0.5793 (6%) | 0.5273 (WB) | 0.4459 (83%) | 0.4152 | **27.9%** | 0.453 / 0.476 / 0.437 |
| `S6_V3_Full_3ch_Chin` | 4.34% | **0.4320** | **0.4601** | 0.5213 / 0.5388 (17%) | 0.4679 (WB) | 0.4327 (83%) | 0.3562 | **22.7%** | 0.416 / 0.433 / 0.407 |
| `S7_V3_EyeBlack_2ch` | 3.16% | **0.4706** | **0.4913** | 0.5108 / 0.5217 (28%) | 0.5489 (WB) | 0.4046 (100%) | 0.4513 | **37.5%** | 0.457 / 0.475 / 0.447 |
| `S8_V3_EyeBlack_3ch_Chin` | 4.01% | **0.4255** | **0.4498** | 0.4525 / 0.4710 (50%) | 0.4876 (WB) | 0.3839 (100%) | 0.3452 | **33.1%** | 0.409 / 0.429 / 0.400 |

## Vyexportované 300 DPI A4 tlačové hárky
- 3 nálepky (`cheeks_chin`, `ID: V3-UNIV-3CH`, 62×20.5mm + 15mm): `/home/kozel/fiit/ING/diplomka/face-recognition-adversarial/printable_sheets/2026-11-21_A4_V3_UNIVERSAL_3CH_62x15mm_300DPI.pdf` (`/home/kozel/fiit/ING/diplomka/face-recognition-adversarial/printable_sheets/2026-11-21_A4_V3_UNIVERSAL_3CH_62x15mm_300DPI.png`)
- 2 nálepky (`2_cheeks`, `ID: V3-UNIV-2CH`, 62×20.5mm + 15mm): `/home/kozel/fiit/ING/diplomka/face-recognition-adversarial/printable_sheets/2026-11-21_A4_V3_UNIVERSAL_2CH_62x15mm_300DPI.pdf` (`/home/kozel/fiit/ING/diplomka/face-recognition-adversarial/printable_sheets/2026-11-21_A4_V3_UNIVERSAL_2CH_62x15mm_300DPI.png`)
- Eye-Black + Brada (`eye_black_chin`, `ID: V3-EYEBLACK`, 62×20.5mm + 25×9.5mm + 15mm): `/home/kozel/fiit/ING/diplomka/face-recognition-adversarial/printable_sheets/2026-11-21_A4_V3_EYEBLACK_300DPI.pdf` (`/home/kozel/fiit/ING/diplomka/face-recognition-adversarial/printable_sheets/2026-11-21_A4_V3_EYEBLACK_300DPI.png`)
- Celkový čas behu: `1630.5s`
