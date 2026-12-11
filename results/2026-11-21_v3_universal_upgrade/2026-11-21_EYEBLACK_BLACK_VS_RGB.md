# Porovnanie: Čistá čierna kontrola vs. Athlete-Black v3 vs. RGB v3 (`Eye-Black`)

| Konfigurácia | Occ % | Clean Mean | PrintSim | ArcFace Clean / Print (ASR) | R100 Clean | AdaFace Clean (ASR) | FaceNet Clean | PAD Clean | Multi-Cam (Web / Phone / CCTV) |
|---|---:|---:|---:|---|---:|---|---|---:|---|
| `Ctrl_PlainBlack_EB_2ch` | 3.16% | **0.6120** | **0.6142** | 0.6373 / 0.6326 (0%) | 0.7364 | 0.5904 (17%) | 0.6561 | **51.8%** | 0.580 / 0.616 / 0.551 |
| `Ctrl_PlainBlack_EB_3ch` | 4.01% | **0.6031** | **0.6038** | 0.6255 / 0.6073 (0%) | 0.7225 | 0.5744 (17%) | 0.6401 | **32.0%** | 0.568 / 0.608 / 0.540 |
| `V3_AthleteBlack_EB_2ch` | 3.16% | **0.4911** | **0.5077** | 0.5292 / 0.5376 (28%) | 0.5524 | 0.4223 (100%) | 0.4924 | **46.7%** | 0.472 / 0.493 / 0.463 |
| `V3_AthleteBlack_EB_3ch_Chin` | 4.01% | **0.4456** | **0.4728** | 0.5002 / 0.5131 (33%) | 0.5047 | 0.3914 (100%) | 0.3657 | **37.1%** | 0.425 / 0.449 / 0.418 |
| `S7_RGB_EyeBlack_2ch` | 3.16% | **0.4706** | **0.4913** | 0.5108 / 0.5216 (28%) | 0.5489 | 0.4046 (100%) | 0.4513 | **37.5%** | 0.457 / 0.475 / 0.447 |
| `S8_RGB_EyeBlack_3ch_Chin` | 4.01% | **0.4255** | **0.4498** | 0.4525 / 0.4710 (50%) | 0.4876 | 0.3839 (100%) | 0.3452 | **33.1%** | 0.409 / 0.429 / 0.400 |

- **300 DPI A4 hárok (`ID: V3-EB-BLK`):** `/home/kozel/fiit/ING/diplomka/face-recognition-adversarial/printable_sheets/2026-11-21_A4_V3_EYEBLACK_ATHLETE_BLACK_300DPI.pdf` (`/home/kozel/fiit/ING/diplomka/face-recognition-adversarial/printable_sheets/2026-11-21_A4_V3_EYEBLACK_ATHLETE_BLACK_300DPI.png`)
- **Čas behu:** `881.4s`
