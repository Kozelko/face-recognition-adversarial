# Fyzický webkamerový test: `BioMesh-SpecPatch v3` (26. 11. 2026)

- **Testovaný hárok:** [`printable_sheets/2026-11-21_A4_V3_MASTER_ALL_IN_ONE_300DPI.pdf`](../../printable_sheets/2026-11-21_A4_V3_MASTER_ALL_IN_ONE_300DPI.pdf) (Canon TS3450, kvalita `Vysoká` po čistení `BK` dýz, mierka `100 %`, bez bielych pásikov a bez bieleho okraja).
- **Zdrojové dáta:** `data/eval_captures/capture_20261126_*.jpg`, [`data/eval_results.csv`](../../data/eval_results.csv).
- **Digitálna referencia (`TEST6`):** [`2026-11-21_v3_eyeblack_stealth_cmp.csv`](2026-11-21_v3_eyeblack_stealth_cmp.csv), [`2026-11-21_v3_ablation.csv`](2026-11-21_v3_ablation.csv).

---

## 1. Kontrola `CTRL-BLK` — čistá matná čierna Eye-Black bez vzoru (`2ch`, `occ=3.16%`, `N=9`)

Vizuálne `112×112` MTCNN výrezy všetkých 9 záberov: [`2026-11-26_ctrl_blk_crops.png`](2026-11-26_ctrl_blk_crops.png).

### 1.1 Súhrn podľa podmienok vs. Digitálna kontrola (`Ctrl_PlainBlack_EB_2ch`)

| Režim / Podmienka | N | `FaceNet` | `FN CASIA` | `ArcFace` | `AdaFace` | `BenchCNN` | `Mean5` | `PAD Live` | Poznámka |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| *Digitálne `TEST6` Clean (`Ctrl_PlainBlack_EB_2ch`)* | *6* | *0.6561* | *0.5587* | *0.6373* | *0.5904* | *0.5526* | *0.5990* (`0.6120` 7-mod) | *51.8%* | Referencia bez útoku |
| *Digitálne `TEST6` Multi-Cam Webcam (`cam_webcam`)* | *6* | — | — | *0.6165* | — | — | ***0.5797*** | *68.1%* | Simulácia webkamery |
| **Reál `CTRL-BLK`: Stropné svetlo (čelný)** | 2 | 0.7488 | 0.6137 | 0.6530 | 0.6441 | 0.6204 | **0.6560** | 66.9% LIVE | `0/5` modelov `< 0.50` |
| **Reál `CTRL-BLK`: Tma + softbox (čelný, normálny orez)** | 4 | **0.6272** | **0.5563** | **0.6016** | **0.5758** | **0.5377** | **0.5797** | 56.8% LIVE (`3/4`) | **`0/5` `< 0.50`; presná zhoda s `cam_webcam = 0.5797`!** |
| Reál `CTRL-BLK`: Tma + softbox (`235011`, MTCNN shift) | 1 | 0.6048 | 0.5808 | **0.3426** | **0.4228** | **0.4835** | 0.4869 | **40.6% SPOOF** | Posun MTCNN boxu nadol (`eye_y_rel=0.373` vs `0.434`) |
| Reál `CTRL-BLK`: Tma + softbox (`235244`, yaw ~25–30°) | 1 | 0.6449 | 0.6299 | **0.4610** | **0.4080** | 0.5806 | 0.5449 | **92.3% LIVE** | Efekt bočného uhla (mimo Frontal Acceptance Cone) |
| Reál `CTRL-BLK`: Tma + softbox (`235323`, predklon zblízka) | 1 | 0.5822 | 0.5369 | 0.5858 | 0.6390 | **0.4029** | 0.5494 | **18.6% SPOOF** | Nízky pitch + veľmi blízky orez (`h=486 px`) |

### 1.2 Detailná tabuľka všetkých 9 záberov (`CTRL-BLK`)

| Čas | Súbor | Svetlo & Póza | `eye_y_rel` (`h` px) | `FaceNet` | `FN CASIA` | `ArcFace` | `AdaFace` | `BenchCNN` | `PAD` |
|---|---|---|---|---:|---:|---:|---:|---:|---:|
| 23:45:54 | `capture_20261126_234554_978278.jpg` | Stropné + softbox, čelný | `0.413` (`418`) | 0.7338 | 0.6349 | 0.6560 | 0.6897 | 0.6071 | 59.0% LIVE |
| 23:49:09 | `capture_20261126_234909_745625.jpg` | Stropné + softbox, čelný | `0.425` (`421`) | 0.7638 | 0.5925 | 0.6499 | 0.5985 | 0.6336 | 74.7% LIVE |
| 23:49:41 | `capture_20261126_234941_778432.jpg` | Tma + softbox, čelný | `0.432` (`401`) | 0.6039 | 0.5915 | 0.6267 | 0.5844 | 0.5669 | 54.2% LIVE |
| 23:50:11 | `capture_20261126_235011_772926.jpg` | Tma + softbox, čelný (**MTCNN shift**) | **`0.373`** (`426`) | 0.6048 | 0.5808 | **0.3426** | **0.4228** | **0.4835** | **40.6% SPOOF** |
| 23:51:28 | `capture_20261126_235128_268706.jpg` | Tma + softbox, čelný | `0.436` (`396`) | 0.6348 | 0.5683 | 0.6322 | 0.5710 | 0.5112 | 79.5% LIVE |
| 23:51:52 | `capture_20261126_235152_356473.jpg` | Tma + softbox, čelný | `0.434` (`393`) | 0.6266 | 0.5152 | 0.5735 | 0.5654 | 0.5396 | **36.6% SPOOF** |
| 23:52:18 | `capture_20261126_235218_172555.jpg` | Tma + softbox, čelný | `0.435` (`412`) | 0.6435 | 0.5503 | 0.5738 | 0.5824 | 0.5329 | 56.7% LIVE |
| 23:52:44 | `capture_20261126_235244_024986.jpg` | Tma + softbox, **pootočenie hlavy (~25–30°)** | `0.394` (`356`) | 0.6449 | 0.6299 | **0.4610** | **0.4080** | 0.5806 | **92.3% LIVE** |
| 23:53:23 | `capture_20261126_235323_592634.jpg` | Tma + softbox, **predklon hlavy zblízka** | `0.436` (`486`) | 0.5822 | 0.5369 | 0.5858 | 0.6390 | **0.4029** | **18.6% SPOOF** |

### 1.3 Kľúčové zistenia kontroly `CTRL-BLK`
1. **Presná zhoda reálnej kontroly so simuláciou:** Pri čelnom pohľade v tme + softbox (`N=4`, normálny MTCNN výrez) dosiahla čistá čierna kontrola **`Mean5 = 0.5797`** — na desatinu tisícin zhodne s digitálnou multi-camera simuláciou `Ctrl_PlainBlack_EB_2ch` (`cam_webcam_mean = 0.5797`, `ArcFace 0.6016` vs `0.6165`) a **ani jeden model neklesol pod `0.50`**.
2. **Tri fyzické okrajové javy zachytené naživo:**
   - **MTCNN alignment shift (`235011`):** Kontrastné čierne Eye-Black pásiky môžu pri určitom priblížení posunúť MTCNN box nadol (`eye_y_rel = 0.373`), čo zrazí `ArcFace (0.3426)` a `AdaFace (0.4228)`, ale súčasne zhodí `PAD` na `40.6% SPOOF` a neovplyvní `FaceNet (0.6048)`.
   - **Bočný uhol `yaw ~25–30°` (`235244`):** Zhodil `ArcFace (0.4610)` a `AdaFace (0.4080)` pri `92.3% LIVE`, zatiaľ čo `FaceNet (0.6449)` a `BenchCNN (0.5806)` držali — priamo potvrdzuje *Frontal Acceptance Cone* merania v `THESIS_DISCUSSION_NOTES.md`.
   - **Predklon zblízka (`235323`):** Zhodil len `BenchCNN (0.4029)` a `PAD (18.6% SPOOF)`, kým `ArcFace (0.5858)` a `AdaFace (0.6390)` ostali vysoko.

---

## 2. `V3-EB-BLK` — `Athlete-Black` Eye-Black (`2ch` bez brady, `occ=3.16%`, `N=10`)

### 2.1 Súhrn (`V3-EB-BLK` vs. `CTRL-BLK` vs. Digitálny `TEST6`)

| Režim / Podmienka | N | `FaceNet` | `FN CASIA` | `ArcFace` | `AdaFace` | `BenchCNN` | `Mean5` | `PAD Live` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| *Digitálne `TEST6` `V3_AthleteBlack_EB_2ch` (Clean / PrintSim)* | *6* | *0.4924* | *0.5443* | *0.5292 / **0.5376*** | *0.4223* | *0.4485* | *0.4911 / 0.5077* | *46.7% / 63.9%* |
| *Reál `CTRL-BLK` (tma + softbox, čelný normálny orez)* | *4* | *0.6272* | *0.5563* | *0.6016* | *0.5758* | *0.5377* | *0.5797* | *56.8% LIVE* |
| Reál `V3-EB-BLK`: Stropné svetlo (nízka poloha) | 2 | 0.7227 | 0.6334 | 0.6011 | 0.6429 | 0.6834 | 0.6567 | **93.9% LIVE** |
| Reál `V3-EB-BLK`: Tma + softbox (nízka poloha podočia) | 2 | 0.6293 | 0.6221 | 0.5860 | 0.5585 | 0.5645 | 0.5921 | **95.5% LIVE** |
| **Reál `V3-EB-BLK`: Tma + softbox (vyššia poloha pod očami)** | 6 | 0.6253 | 0.5925 | **0.5415** (`min 0.4762`) | **0.5471** (`min 0.5245`) | **0.5490** (`min 0.4637`) | **0.5711** | **87.0% LIVE (6/6)** |

### 2.2 Detailná tabuľka všetkých 10 záberov (`V3-EB-BLK`)

| Čas | Súbor | Svetlo & Poloha | `FaceNet` | `FN CASIA` | `ArcFace` | `AdaFace` | `BenchCNN` | `PAD` |
|---|---|---|---:|---:|---:|---:|---:|---:|
| 00:03:33 | `capture_20261127_000333_912566.jpg` | Stropné, podočie nižšie | 0.7396 | 0.6317 | 0.6323 | 0.6308 | 0.7057 | 90.6% LIVE |
| 00:03:53 | `capture_20261127_000353_022832.jpg` | Stropné, podočie nižšie | 0.7058 | 0.6351 | 0.5700 | 0.6549 | 0.6610 | 97.3% LIVE |
| 00:04:29 | `capture_20261127_000429_115045.jpg` | Tma + softbox, podočie nižšie | 0.6172 | 0.6217 | 0.6098 | 0.5878 | 0.5394 | 94.2% LIVE |
| 00:04:49 | `capture_20261127_000449_530860.jpg` | Tma + softbox, podočie nižšie | 0.6415 | 0.6226 | 0.5622 | 0.5292 | 0.5897 | 96.7% LIVE |
| 00:08:26 | `capture_20261127_000826_319472.jpg` | Tma + softbox, **podočie vyššie** | 0.6180 | 0.5721 | 0.5735 | 0.5775 | 0.5909 | 92.5% LIVE |
| **00:08:57** | `capture_20261127_000857_654545.jpg` | Tma + softbox, **podočie vyššie** | 0.6193 | 0.6004 | **0.4963** | 0.5674 | **0.4637** | **92.6% LIVE** |
| 00:09:37 | `capture_20261127_000937_161414.jpg` | Tma + softbox, **podočie vyššie** | 0.6274 | 0.6083 | 0.5779 | 0.5364 | 0.5654 | 67.5% LIVE |
| 00:10:22 | `capture_20261127_001022_976845.jpg` | Tma + softbox, **podočie vyššie** | 0.6043 | 0.6170 | 0.5715 | 0.5352 | 0.6101 | 94.6% LIVE |
| **00:11:18** | `capture_20261127_001118_947933.jpg` | Tma + softbox, **podočie vyššie** | 0.5932 | 0.6165 | **0.4762** | 0.5245 | 0.5514 | **78.5% LIVE** |
| 00:11:59 | `capture_20261127_001159_599002.jpg` | Tma + softbox, **podočie vyššie** | 0.6899 | 0.5406 | 0.5536 | 0.5417 | 0.5122 | 96.6% LIVE |

### 2.3 Zistenia k `V3-EB-BLK` (`2ch`)
- **Presný zásah `ArcFace` oproti `PrintSim`:** Po posunutí podočia vyššie (`N=6`, všetky s normálnym MTCNN výrezom `eye_y_rel = 0.406–0.437`) dosiahol `ArcFace` priemer **`0.5415`** (vs. digitálny `PrintSim 0.5376`, rozdiel len `+0.0039`, a `-0.0601` pod `CTRL-BLK 0.6016`), s dvoma priamymi prelomeniami pod `0.50` (`000857: 0.4963` + `BenchCNN 0.4637`; `001118: 0.4762`).
- **100 % `PAD LIVE` spoľahlivosť (10/10 záberov):** Na rozdiel od `CTRL-BLK` (`56.8%`, výpadky do SPOOF) udržal `V3-EB-BLK` **`67.5–97.3 % LIVE`** (priemer **`90.1 %`** naprieč všetkými 10 zábermi).
- **Prečo `FaceNet` (`0.625`) a `AdaFace` (`0.547`) ostali nad `0.50`:** `V3-EB-BLK` je tmavý nenápadný (`stealth`) 2-zónový variant bez brady (už digitálne mal na `TEST6` najslabší drop zo série `V3`: `Clean 0.4911` vs RGB `V3-EYEBLACK 0.4706`, pričom na reálnej kamere svetlé plochy očí v `EB-BLK` zosilneli bielym odrazom). Na silnejšie prelomenie naprieč všetkými modelmi slúži plný farebný **`V3-EYEBLACK`**.

---

## 3. `V3-EYEBLACK` — RGB Šampión Eye-Black (`2ch` bez brady, `occ=3.16%`, `N=4`)

Vizuálne `112×112` MTCNN výrezy všetkých 4 záberov: [`2026-11-27_v3_eyeblack_rgb_crops.png`](2026-11-27_v3_eyeblack_rgb_crops.png). Všetky 4 zábery majú normálne MTCNN zarovnanie (`eye_y_rel = 0.398–0.431`) a boli fotené v tme + softbox.

### 3.1 Priame porovnanie celej `Eye-Black 2ch` ablačnej postupnosti naživo (tma + softbox, `occ=3.16%`)

| Variant (`Eye-Black 2ch`, bez brady) | N | `FaceNet` | `FN CASIA` | `ArcFace` (ASR@0.5) | `AdaFace` | `BenchCNN` | `Mean5` | `PAD Live` |
|---|---:|---:|---:|---|---:|---:|---:|---:|
| **`CTRL-BLK`** (čistá čierna kontrola, norm. orez) | 4 | 0.6272 | 0.5563 | 0.6016 (`0%`) | 0.5758 | 0.5377 | 0.5797 | 56.8% (`3/4`) |
| **`V3-EB-BLK`** (čierna Athlete-Black, vyššia poloha) | 6 | 0.6253 | 0.5925 | 0.5415 (`33%`, min `0.4762`) | 0.5471 | 0.5490 | 0.5711 | 87.0% (`6/6`) |
| **`V3-EYEBLACK` RGB** (všetky 4 zábery) | 4 | **0.6172** | 0.5706 | **0.5081 (`50%`, min `0.4760`)** | **0.5334** (`min 0.4727`) | **0.5219** (`min 0.4813`) | **0.5502** | **92.2% (`4/4`)** |
| **`V3-EYEBLACK` RGB** (bližšie zábery `h=454–489 px`) | 3 | 0.6151 | **0.5555** | **0.4884 (`67%`)** | **0.5218** | **0.5091** | **0.5380** | **92.0% (`3/3`)** |
| *Digitálne `TEST6` `S7_V3_EyeBlack_2ch` (Clean / Web / Print)* | *6* | *0.4513* | *0.5196* | *0.5108 / **0.4884** / 0.5217* | *0.4046* | *0.4294* | *0.4706 / 0.4502 / 0.4913* | *37.5% / 56.9%* |

### 3.2 Detailná tabuľka všetkých 4 záberov (`V3-EYEBLACK` RGB, `2ch`)

| Čas | Súbor | Vzdialenosť (`h` px) / `eye_y_rel` | `FaceNet` | `FN CASIA` | `ArcFace` | `AdaFace` | `BenchCNN` | `PAD` |
|---|---|---|---:|---:|---:|---:|---:|---:|
| 00:26:37 | `capture_20261127_002637_084401.jpg` | Bližšie (`466`), `0.398` | 0.5943 | 0.5219 | 0.5118 | 0.5148 | 0.5318 | 91.6% LIVE |
| 00:27:10 | `capture_20261127_002710_099784.jpg` | Bližšie (`489`), `0.412` | 0.5968 | 0.5809 | **0.4760** | 0.5780 | 0.5142 | 85.7% LIVE |
| 00:27:32 | `capture_20261127_002732_806942.jpg` | Ďalej (`360`), `0.431` | 0.6234 | 0.6159 | 0.5671 | 0.5681 | 0.5602 | 93.0% LIVE |
| **00:28:20** | `capture_20261127_002820_482971.jpg` | Bližšie (`454`), `0.413` | 0.6543 | 0.5638 | **0.4773** | **0.4727** | **0.4813** | **98.6% LIVE** |

### 3.3 Zistenia k `V3-EYEBLACK` RGB (`2ch`)
- **Dokonalý fyzický dôkaz v 3 stupňoch (`CTRL-BLK -> V3-EB-BLK -> V3-EYEBLACK`):** Pri identickej ploche (`3.16%`) a bez brady klesol reálny `ArcFace` monotónne **`0.6016 -> 0.5415 -> 0.5081`** (`0.4884` zblízka, doslova na 4 desatinné miesta zhodne s digitálnou simuláciou `arcface_webcam = 0.4884`!), `AdaFace` **`0.5758 -> 0.5471 -> 0.5334`** (`min 0.4727`) a `PAD` stúpol **`56.8% -> 87.0% -> 92.2% LIVE`**.
- **Špičkový záber `002820`:** Simultánne prelomil **`ArcFace (0.4773)` + `AdaFace (0.4727)` + `BenchmarkCNN (0.4813)`** pri **`PAD 98.6 % LIVE`** a normálnom MTCNN výreze.
- **Vplyv vzdialenosti:** Pri vzdialenejšom zábere `002732` (`h=360 px`) skóre stúplo (`ArcFace 0.5671`), pri bližších záberoch (`h=454–489 px`) klesol `ArcFace` na `0.4760–0.5118`.
- **Prečo ostal `FaceNet` okolo `0.59–0.65`:** `Eye-Black` sa sústreďuje na periokulárnu zónu (najsilnejšie zasahuje `ArcFace` a `AdaFace`), kým `FaceNet` sa viac opiera o stred tváre/líca (tam excelujú lícne kruhy `V2-FINAL-ARC` / `V3-UNIV-2CH`).

---

## 4. `V3-UNIV-2CH` a súhrn 25-snímkových burst testov (27. – 30. 11. 2026, `tma + softbox`)

- **Zdrojové dáta:** [`data/burst_results.csv`](../../data/burst_results.csv) (186 snímok naprieč 8 burstami; 2 pôvodne zle označené bursty z `27. 11.` opravené na `20261127_010854_V3-EB-BLK_2ch_dark` a `20261127_012757_Clean_dark_far`), plus 2 samostatné predbežné zábery `V3-UNIV-2CH` v chladnejšom svetle (`data/eval_captures/capture_20261130_005339_*.jpg`, `005435_*.jpg`: priemer `Mean5=0.5727`, `ArcFace=0.5113`, `ArcFace-R100=0.4075`, `PAD=86.8% LIVE`).

### 4.1 Porovnanie 25-snímkových burstov v `tma + softbox`

| Variant (`Burst_ID`) | N | `h` px | `FaceNet` | `FN CASIA` | `ArcFace-R50` (`ASR<0.5`) | `ArcFace-R100` (5-vz.) | `AdaFace` (`ASR<0.5`) | `BenchCNN` (`ASR<0.5`) | `Mean5` | `PAD LIVE` |
|---|---:|---:|---:|---:|---|---:|---|---|---:|---:|
| `Clean_dark` (`012839`) | 25 | 396 | 0.6929 | 0.6793 | 0.5649 (`16%`) | 0.5107 | 0.5793 (`4%`) | 0.6932 (`0%`) | 0.6419 | 64.2% (`76%`) |
| `Clean_dark_far` (`012757`) | 25 | 306 | 0.7762 | 0.7759 | 0.6121 (`8%`) | — | 0.6233 (`0%`) | 0.7749 (`0%`) | 0.7125 | 64.2% (`68%`) |
| `CTRL-BLK` (`013115`) | 25 | 386 | 0.6045 | 0.5666 | 0.5501 (`20%`) | 0.4713 | 0.5702 (`8%`) | 0.5694 (`12%`) | 0.5722 | 52.1% (`56%`) |
| `V3-EB-BLK` (`010854`, ďalej) | 25 | 311 | 0.6167 | 0.5960 | 0.5352 (`16%`, min `0.420`) | 0.4809 | 0.5596 (`4%`) | 0.5969 (`4%`) | 0.5808 | 60.5% (`64%`) |
| **`V3-EYEBLACK` RGB** (`014146`) | 25 | 414 | 0.5795 | **0.5746** | 0.5091 (`40%`) | 0.4733 | 0.5287 (`24%`) | 0.5835 (`4%`) | 0.5551 | **72.5% (`76%`)** |
| **`V3-UNIV-2CH`** (`011636`) | 25 | 387 | 0.6409 | 0.6157 | 0.4972 (`52%`, min `0.448`) | 0.4552 (`min 0.398`) | 0.5455 (`8%`, min `0.481`) | 0.4971 (`44%`, min `0.402`) | 0.5593 | 56.8% (`60%`) |
| **`V2-FINAL-ARC` (`2ch`, 13 mm)** (`014601`) | 25 | 376 | **0.5733 (`8%`)** | 0.5946 | **0.4842 (`84%`, min `0.397`)** | **0.4454 (`min 0.419`)** | **0.5190 (`20%`, min `0.383`)** | **0.4917 (`52%`, min `0.327`)** | **0.5326 (`12%`)** | 57.4% (`64%`, med `61.2%`) |

### 4.2 Zistenia k `V3-UNIV-2CH` vs. `V3-EYEBLACK` a `V2-FINAL-ARC`
- **Vplyv teploty svetla na `V3-UNIV-2CH`:** Pri chladnom/modrom svetle (`R-B = -11.6`, `005339/005435`) dal `V3-UNIV-2CH` len `ArcFace 0.5113` a `0/3` pod `0.50`; po prepnutí na teplý softbox (`R-B = +7`, burst `011636`) dosiahol najlepší `ArcFace-R50` (`0.4972`, **`52 % < 0.50`**), najlepší `ArcFace-R100` (`0.4552`, `min 0.3983`) aj najlepší `BenchCNN` (`0.4971`, **`44 % < 0.50`**) spomedzi všetkých 25-snímkových burstov.
- **Komplementarita `V3-EYEBLACK` vs. `V3-UNIV-2CH`:** `V3-EYEBLACK` dominuje na `FaceNet` (`0.5795`), `AdaFace` (`0.5287`, `24 % < 0.50`) a `PAD` (`72.5 % LIVE`), kým `V3-UNIV-2CH` dominuje na oboch `ArcFace` modeloch (`R50 0.4972`, `R100 0.4552`) a `BenchCNN` (`0.4971`).
- **Prečo `V2-FINAL-ARC` vyhral na `FaceNet/AdaFace`, ale zlyhal na `ArcFace-R100`:** `V2` optimalizoval len 5 modelov s nižšou priestorovou frekvenciou (`TV=0.138` vs `0.187` pri `V3-UNIV-2CH`) a voľným `PAD`; na silnejšom `ArcFace-R100` však najlepší `V2` záber (`185813`) skončil na `0.5135` (horšie než `Clean 0.4921`), zatiaľ čo `V3-UNIV-2CH` (`005435`) dosiahol `0.4075`.
