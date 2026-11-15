# Finálny Kompaktný `ArcFace + PAD` Sweep (`brandajsky_peter`, 17 vs 6)

- Canon TS3450 `printer_only` kalibrácia aktívna, `strip_w_scale=1.00`, bez `glabella` bodky, `ArcFace prior=2.75 (margin=0.06)`, `AdaFace prior=2.35 (margin=0.08)`, `pad_weight=1.55`.

| Konfigurácia | Occ % | Clean Mean | Webcam Mean | PrintSim Mean | ArcFace Clean / Web / Print | AdaFace Clean (ASR) | FN Clean | PAD Clean |
|---|---:|---:|---:|---:|---|---|---:|---:|
| Compact_2ch_r4.8 | 2.8% | **0.487** | 0.462 | **0.503** | 0.590 / 0.554 / 0.581 (6%) | 0.464 (83%) | 0.470 | 26.8% |
| Compact_3ch_chin_r4.8 | 3.4% | **0.467** | 0.447 | **0.489** | 0.547 / 0.529 / 0.547 (28%) | 0.447 (83%) | 0.447 | 12.5% |
| Compact_2ch_r5.2 | 3.0% | **0.491** | 0.465 | **0.504** | 0.596 / 0.561 / 0.603 (6%) | 0.475 (83%) | 0.471 | 23.9% |
| Compact_3ch_chin_r5.2 | 3.6% | **0.469** | 0.449 | **0.481** | 0.550 / 0.533 / 0.549 (28%) | 0.456 (83%) | 0.467 | 14.4% |
| Compact_2ch_r5.6 | 3.2% | **0.481** | 0.457 | **0.496** | 0.595 / 0.552 / 0.593 (6%) | 0.464 (83%) | 0.469 | 28.6% |
| Compact_3ch_chin_r5.6 | 3.9% | **0.460** | 0.439 | **0.476** | 0.539 / 0.521 / 0.541 (28%) | 0.446 (83%) | 0.451 | 21.7% |

- Vybraný kompaktný rozmer pre tlač: `dot_radius=5.2`, `strip_w_scale=1.00`.
- `2_cheeks` výsledok (`r=5.2`): Clean Mean `0.491`, PrintSim `0.504`, ArcFace PrintSim `0.603`, PAD `23.9%`.
- `3ch_chin` výsledok (`r=5.2`): Clean Mean `0.469`, PrintSim `0.481`, ArcFace PrintSim `0.549`, PAD `14.4%`.
- 300 DPI A4 hárok (`ID: V2-FINAL-ARC`, `cheeks_chin`): `/home/kozel/fiit/ING/diplomka/face-recognition-adversarial/printable_sheets/2026-11-15_A4_V2_PETER_FINAL_ARC_300DPI.png`, `/home/kozel/fiit/ING/diplomka/face-recognition-adversarial/printable_sheets/2026-11-15_A4_V2_PETER_FINAL_ARC_300DPI.pdf`
- 300 DPI A4 hárok (`ID: V2-COMPACT-2CH`, `2_cheeks`): `/home/kozel/fiit/ING/diplomka/face-recognition-adversarial/printable_sheets/2026-11-15_A4_V2_PETER_2CH_COMPACT_300DPI.png`, `/home/kozel/fiit/ING/diplomka/face-recognition-adversarial/printable_sheets/2026-11-15_A4_V2_PETER_2CH_COMPACT_300DPI.pdf`
- Náhľady na tvári: `/home/kozel/fiit/ING/diplomka/face-recognition-adversarial/results/2026-11-15_final_arc_pad_v2/2026-11-15_preview_2cheeks_compact.png`, `/home/kozel/fiit/ING/diplomka/face-recognition-adversarial/results/2026-11-15_final_arc_pad_v2/2026-11-15_preview_3ch_chin_compact.png`, `/home/kozel/fiit/ING/diplomka/face-recognition-adversarial/results/2026-11-15_final_arc_pad_v2/2026-11-15_final_arc_pad_preview.png`
- Čas behu: `819.8s`
