# 🖨️ Tlačové hárky pre fyzický útok (Kompletný archív všetkých iterácií)

Tento priečinok združuje **všetky prototypy a tlačové hárky od začiatku výskumu** (od 2. októbra 2026 až po súčasnosť), systematicky rozdelené podľa presných dátumov ich vzniku.

---

## 🌟 AKTUÁLNA VERZIA v4 (30. 11. 2026 – Čistý V2→V4 motor + Size Breakpoint Sweep + Eye-Black)

Pripravené na tlač (jediný aktívny súbor v koreni `printable_sheets/`; všetky staršie iterácie sú roztriedené v dátumových priečinkoch nižšie):

* **[`2026-11-30_A4_V4_SIZE_SWEEP_ALL_IN_ONE_300DPI.pdf`](file:///home/kozel/fiit/ING/diplomka/face-recognition-adversarial/printable_sheets/2026-11-30_A4_V4_SIZE_SWEEP_ALL_IN_ONE_300DPI.pdf)** (⭐ **AKTUÁLNY HÁROK NA TLAČ — 100 % / Actual Size, 300 DPI**)
  - Jednotný `V2→V4` recept (`eot_batch=18`, 2-fázové low-LR vyhladenie, `Hard PAD`, `Canon TS3450 printer_only`, `ArcFace-R100` meraný čisto ako black-box):
    1. **`[V4-XS]`** `50.2×16.6 mm` / `11 mm` kruhy (`occ=2.56%`, `PrintSim 0.499`, `1` sada)
    2. **`[V4-S]`** `55.2×18.2 mm` / `13 mm` kruhy (`occ=2.91%`, `PrintSim 0.489`, `2` sady)
    3. **`[V4-M]`** `62.0×20.5 mm` / `15 mm` kruhy (`occ=3.50%`, `PrintSim 0.471`, `Arc ASR 22%`, `2` sady)
    4. **`[V4-L]`** `67.0×22.1 mm` / `18 mm` kruhy (`occ=4.32%`, `PrintSim 0.445`, `1` sada)
    5. **`[V4-EB]`** `62.0×20.5 mm` / `25×9.5 mm` Eye-Black (`occ=3.16%`, **`PrintSim 0.438`**, **`PAD 46–61%`**, `2` sady)
  - PNG náhľad: [`2026-11-30_A4_V4_SIZE_SWEEP_ALL_IN_ONE_300DPI.png`](file:///home/kozel/fiit/ING/diplomka/face-recognition-adversarial/printable_sheets/2026-11-30_A4_V4_SIZE_SWEEP_ALL_IN_ONE_300DPI.png) | Report: [`results/2026-11-30_v4_size_sweep/2026-11-30_V4_REPORT.md`](file:///home/kozel/fiit/ING/diplomka/face-recognition-adversarial/results/2026-11-30_v4_size_sweep/2026-11-30_V4_REPORT.md).

---

## 📦 ARCHÍV VERZIE v3 (`2026-11-21_v3_universal/` – 7-modelový ensemble + Multi-ArcFace + Eye-Black)

Kamerovo-nezávislá verzia `v3` (`printer_only` gamut Canon TS3450 + univerzálny multi-camera EoT + `ArcFace-R100-Glint360K` + tvrdý PAD constraint + obnovené realistické rozmery `62.0×20.5 mm` nosová páska, `15.0 mm` bodky / `25.0×9.5 mm` podočné Eye-Black):

### 📦 0. KOMPLETNÝ ALL-IN-ONE HÁROK NA JEDNO VYTLAČENIE (VŠETKÝCH 5 VARIANT NA 1 STRANE A4)
* **[`2026-11-21_v3_universal/2026-11-21_A4_V3_MASTER_ALL_IN_ONE_300DPI.pdf`](file:///home/kozel/fiit/ING/diplomka/face-recognition-adversarial/printable_sheets/2026-11-21_v3_universal/2026-11-21_A4_V3_MASTER_ALL_IN_ONE_300DPI.pdf)**
  - Na jednej 300 DPI strane (mierka 1:1 bez škálovania, horné + dolné `50.0 mm` meradlo):
    1. **`[V3-EYEBLACK]`** RGB Eye-Black + Brada (`2` sady: hlavná + rezerva)
    2. **`[V3-EB-BLK]`** Čierna Athlete-Black Eye-Black + Brada (`2` sady: hlavná + rezerva)
    3. **`[V3-UNIV-3CH]`** RGB Kruhy 15 mm + Brada modulárne (`2` sady: hlavná + rezerva)
    4. **`[V3-UNIV-2CH]`** RGB Kruhy 15 mm čisto 2 líca (`1` sada)
    5. **`[CTRL-BLK]`** Čistá matná čierna kontrola Eye-Black + Brada (`1` sada)
  - PNG (2480×3508, 300 DPI): [`2026-11-21_v3_universal/2026-11-21_A4_V3_MASTER_ALL_IN_ONE_300DPI.png`](file:///home/kozel/fiit/ING/diplomka/face-recognition-adversarial/printable_sheets/2026-11-21_v3_universal/2026-11-21_A4_V3_MASTER_ALL_IN_ONE_300DPI.png).

### 🏆 1. ODPORÚČANÝ ŠAMPIÓN — EYE-BLACK + BRADA (`ID: V3-EYEBLACK`, `occ=4.01%`)
* **[`2026-11-21_v3_universal/2026-11-21_A4_V3_EYEBLACK_300DPI.pdf`](file:///home/kozel/fiit/ING/diplomka/face-recognition-adversarial/printable_sheets/2026-11-21_v3_universal/2026-11-21_A4_V3_EYEBLACK_300DPI.pdf)**
  - **Rozmery:** `62.0 × 20.5 mm` (stred `14.5 mm`) nosová páska + `25.0 × 9.5 mm` 2× športové podočné Eye-Black pásiky + `15.0 mm` modulárna bradová bodka (možno najprv otestovať bez brady = `S7` `3.16%`, potom prilepiť bradu = `S8` `4.01%`).
  - **Výsledky na nevidenej `TEST6`:** Clean Mean **0.4255** | PrintSim **0.4498** | ArcFace **0.4525** (Print **0.4710**) | ArcFace-R100 **0.4876** | AdaFace **0.3839 (100% ASR)** | FaceNet **0.3452** | Multi-Cam (Web/Phone/CCTV) **0.409 / 0.429 / 0.400** | PAD Clean **33.1 %** (2-zónový bez brady **37.5 %**).
  - PNG (2480×3508, 300 DPI): [`2026-11-21_v3_universal/2026-11-21_A4_V3_EYEBLACK_300DPI.png`](file:///home/kozel/fiit/ING/diplomka/face-recognition-adversarial/printable_sheets/2026-11-21_v3_universal/2026-11-21_A4_V3_EYEBLACK_300DPI.png).

### 🕶️ 1B. NENÁPADNÝ ŠPORTOVÝ EYE-BLACK (`ID: V3-EB-BLK`, `athlete_black`, `occ=3.16–4.01%`)
* **[`2026-11-21_v3_universal/2026-11-21_A4_V3_EYEBLACK_ATHLETE_BLACK_300DPI.pdf`](file:///home/kozel/fiit/ING/diplomka/face-recognition-adversarial/printable_sheets/2026-11-21_v3_universal/2026-11-21_A4_V3_EYEBLACK_ATHLETE_BLACK_300DPI.pdf)**
  - **Rozmery:** zhodné s `V3-EYEBLACK` (`62.0×20.5 mm` + `25.0×9.5 mm` + modulárna `15.0 mm` brada) v tmavom `athlete_black` dizajne (bez neónových RGB farieb).
  - **Výsledky (`TEST6`):** Bez brady (`2ch`, `3.16%`) Clean **0.4911** | Arc **0.5292** | Ada **0.4223** | **PAD 46.7 %**; s bradou (`3ch`, `4.01%`) Clean **0.4456** | PrintSim **0.4728** | Arc **0.5002** | R100 **0.5047** | Ada **0.3914** | Multi-Cam **0.425 / 0.449 / 0.418** | **PAD 37.1 %**.
  - PNG (2480×3508, 300 DPI): [`2026-11-21_v3_universal/2026-11-21_A4_V3_EYEBLACK_ATHLETE_BLACK_300DPI.png`](file:///home/kozel/fiit/ING/diplomka/face-recognition-adversarial/printable_sheets/2026-11-21_v3_universal/2026-11-21_A4_V3_EYEBLACK_ATHLETE_BLACK_300DPI.png).

### 2. KLASICKÉ KRUHOVÉ NÁLEPKY — MODULÁRNE 3 ZÓNY (`ID: V3-UNIV-3CH`, `occ=4.34%`)
* **[`2026-11-21_v3_universal/2026-11-21_A4_V3_UNIVERSAL_3CH_62x15mm_300DPI.pdf`](file:///home/kozel/fiit/ING/diplomka/face-recognition-adversarial/printable_sheets/2026-11-21_v3_universal/2026-11-21_A4_V3_UNIVERSAL_3CH_62x15mm_300DPI.pdf)**
  - **Rozmery:** `62.0 × 20.5 mm` nosová páska + `15.0 mm` 2× lícne kruhy + `15.0 mm` modulárna brada (trénované z `S5` základu — najprv nalepiť 2 líca, potom pridať bradu).
  - **Výsledky (`TEST6`):** Clean Mean **0.4320** | PrintSim **0.4601** | ArcFace **0.5213** (Print **0.5388**) | ArcFace-R100 **0.4679** | AdaFace **0.4327** | FaceNet **0.3562** | Multi-Cam **0.416 / 0.433 / 0.407** | PAD **22.7 %**.
  - PNG: [`2026-11-21_v3_universal/2026-11-21_A4_V3_UNIVERSAL_3CH_62x15mm_300DPI.png`](file:///home/kozel/fiit/ING/diplomka/face-recognition-adversarial/printable_sheets/2026-11-21_v3_universal/2026-11-21_A4_V3_UNIVERSAL_3CH_62x15mm_300DPI.png).

### 3. KLASICKÉ KRUHOVÉ NÁLEPKY — ČISTO 2 LÍCA (`ID: V3-UNIV-2CH`, `occ=3.50%`)
* **[`2026-11-21_v3_universal/2026-11-21_A4_V3_UNIVERSAL_2CH_62x15mm_300DPI.pdf`](file:///home/kozel/fiit/ING/diplomka/face-recognition-adversarial/printable_sheets/2026-11-21_v3_universal/2026-11-21_A4_V3_UNIVERSAL_2CH_62x15mm_300DPI.pdf)**
  - **Rozmery:** `62.0 × 20.5 mm` nosová páska + `15.0 mm` 2× lícne kruhy (bez brady).
  - **Výsledky (`TEST6`):** Clean Mean **0.4720** | PrintSim **0.4971** | ArcFace **0.5734** | ArcFace-R100 **0.5273** | AdaFace **0.4459** | FaceNet **0.4152** | Multi-Cam **0.453 / 0.476 / 0.437** | PAD **27.9 %**.
  - PNG: [`2026-11-21_v3_universal/2026-11-21_A4_V3_UNIVERSAL_2CH_62x15mm_300DPI.png`](file:///home/kozel/fiit/ING/diplomka/face-recognition-adversarial/printable_sheets/2026-11-21_v3_universal/2026-11-21_A4_V3_UNIVERSAL_2CH_62x15mm_300DPI.png).

---

## 📦 ARCHÍV VERZIE v2 (`2026-11-15_v2_final_arc/` – Kompaktná anatomická revízia `55×18.5 mm / 13 mm`)
* **[`2026-11-15_v2_final_arc/2026-11-15_A4_V2_PETER_FINAL_ARC_300DPI.pdf`](file:///home/kozel/fiit/ING/diplomka/face-recognition-adversarial/printable_sheets/2026-11-15_v2_final_arc/2026-11-15_A4_V2_PETER_FINAL_ARC_300DPI.pdf)** (`ID: V2-FINAL-ARC`, 3 nálepky, `r=5.2`)
* **[`2026-11-15_v2_final_arc/2026-11-15_A4_V2_PETER_2CH_COMPACT_300DPI.pdf`](file:///home/kozel/fiit/ING/diplomka/face-recognition-adversarial/printable_sheets/2026-11-15_v2_final_arc/2026-11-15_A4_V2_PETER_2CH_COMPACT_300DPI.pdf)** (`ID: V2-COMPACT-2CH`, 2 nálepky, `r=5.2`)
* **Kalibračný terčík tlačiarne:** [`2026-11-15_v2_final_arc/2026-11-15_A4_COLOR_CALIBRATION_300DPI.pdf`](file:///home/kozel/fiit/ING/diplomka/face-recognition-adversarial/printable_sheets/2026-11-15_v2_final_arc/2026-11-15_A4_COLOR_CALIBRATION_300DPI.pdf)

---

## 📦 ARCHÍV VERZIE v1 (`2026-11-14_v1_4tiery/` & `2026-11-08_v1_tiery/`)
* **4-tier kombinovaný hárok (14. 11.):** [`2026-11-14_v1_4tiery/2026-11-14_A4_KOMBINOVANY_VSETKY_4_TIERY_300DPI.pdf`](file:///home/kozel/fiit/ING/diplomka/face-recognition-adversarial/printable_sheets/2026-11-14_v1_4tiery/2026-11-14_A4_KOMBINOVANY_VSETKY_4_TIERY_300DPI.pdf) (`67×23.5 mm / 18 mm` kruhy).
* **Kombinovaný hárok Tier 4 + Tier 2 (8. 11.):** [`2026-11-08_v1_tiery/2026-11-08_A4_TIER4_plus_TIER2_Kombinovany_Harok.pdf`](file:///home/kozel/fiit/ING/diplomka/face-recognition-adversarial/printable_sheets/2026-11-08_v1_tiery/2026-11-08_A4_TIER4_plus_TIER2_Kombinovany_Harok.pdf) a [`2026-11-08_v1_tiery/2026-11-08_A4_TIER4_ISTOTA_Cierna_s_Logom_CanonTS3450.pdf`](file:///home/kozel/fiit/ING/diplomka/face-recognition-adversarial/printable_sheets/2026-11-08_v1_tiery/2026-11-08_A4_TIER4_ISTOTA_Cierna_s_Logom_CanonTS3450.pdf).

### 🥇 ODPORÚČANÝ KOMBINOVANÝ HÁROK (TIER 4 + TIER 2 NA 1 STRANE A4):
* **[`2026-11-08_A4_TIER4_plus_TIER2_Kombinovany_Harok.pdf`](file:///home/kozel/fiit/ING/diplomka/face-recognition-adversarial/printable_sheets/2026-11-08_A4_TIER4_plus_TIER2_Kombinovany_Harok.pdf)** (⭐ **NAJLEPŠIA VOĽBA NA TLAČ**)
  - Obsahuje **Tier 4 (Istota s bielym logom)** aj **Tier 2 (Čistá športová čierna bez loga)** na jednom jedinom liste papiera A4.
  - Každý stupeň má 2 sady (Sada 1 hlavná, Sada 2 rezerva) + podrobný návod a 2x 50.0 mm kontrolné meradlo.
  - PNG: [`2026-11-08_A4_TIER4_plus_TIER2_Kombinovany_Harok.png`](file:///home/kozel/fiit/ING/diplomka/face-recognition-adversarial/printable_sheets/2026-11-08_A4_TIER4_plus_TIER2_Kombinovany_Harok.png).

### Samostatné hárky (1 list na 1 tier):
1. **[`2026-11-08_A4_TIER4_ISTOTA_Cierna_s_Logom_CanonTS3450.pdf`](file:///home/kozel/fiit/ING/diplomka/face-recognition-adversarial/printable_sheets/2026-11-08_A4_TIER4_ISTOTA_Cierna_s_Logom_CanonTS3450.pdf)** (⭐ **DEFINITÍVNA ISTOTA NA TLAČ**)
   - Čierna športová páska s bielym logom + 2 lícne krúžky (15 mm).
   - AdaFace: **0.3737** | ArcFace: **0.4917** | PAD: **81.3 % LIVE**.
   - PNG: [`2026-11-08_A4_TIER4_ISTOTA_Cierna_s_Logom_CanonTS3450.png`](file:///home/kozel/fiit/ING/diplomka/face-recognition-adversarial/printable_sheets/2026-11-08_A4_TIER4_ISTOTA_Cierna_s_Logom_CanonTS3450.png).
2. **[`2026-11-08_A4_TIER2_Sportova_Cierna_bez_Loga.pdf`](file:///home/kozel/fiit/ING/diplomka/face-recognition-adversarial/printable_sheets/2026-11-08_A4_TIER2_Sportova_Cierna_bez_Loga.pdf)**
   - Čistá matná čierna športová páska bez loga.
   - AdaFace: **0.3409** (najnižšia podobnosť) | ArcFace: **0.4312** | PAD: **85.2 % LIVE**.
   - PNG: [`2026-11-08_A4_TIER2_Sportova_Cierna_bez_Loga.png`](file:///home/kozel/fiit/ING/diplomka/face-recognition-adversarial/printable_sheets/2026-11-08_A4_TIER2_Sportova_Cierna_bez_Loga.png).
3. **[`2026-11-08_A4_TIER3_RGB_s_Logom.pdf`](file:///home/kozel/fiit/ING/diplomka/face-recognition-adversarial/printable_sheets/2026-11-08_A4_TIER3_RGB_s_Logom.pdf)**
   - Plné farebné RGB spektrum s bielym emblémom hviezd.
   - AdaFace: **0.4389** | ArcFace: **0.4881** | PAD: **98.5 % LIVE**.
   - PNG: [`2026-11-08_A4_TIER3_RGB_s_Logom.png`](file:///home/kozel/fiit/ING/diplomka/face-recognition-adversarial/printable_sheets/2026-11-08_A4_TIER3_RGB_s_Logom.png).
4. **[`2026-11-08_A4_TIER1_PLNE_RGB_bez_loga_CanonTS3450.pdf`](file:///home/kozel/fiit/ING/diplomka/face-recognition-adversarial/printable_sheets/2026-11-08_A4_TIER1_PLNE_RGB_bez_loga_CanonTS3450.pdf)**
   - Plné farebné RGB spektrum čisté bez loga.
   - AdaFace: **0.4688** | ArcFace: **0.5084** | PAD: **98.8 % LIVE**.
   - PNG: [`2026-11-08_A4_TIER1_PLNE_RGB_bez_loga_CanonTS3450.png`](file:///home/kozel/fiit/ING/diplomka/face-recognition-adversarial/printable_sheets/2026-11-08_A4_TIER1_PLNE_RGB_bez_loga_CanonTS3450.png).

---

## 📁 Historické podpriečinky prototypov podľa dátumov:

### 1. [`2026-10-02_uplne_prve_prototypy/`](file:///home/kozel/fiit/ING/diplomka/face-recognition-adversarial/printable_sheets/2026-10-02_uplne_prve_prototypy/) (2. október 2026)
* **Pôvod**: Úplne prvé prototypy z commitu `a577d5d`.
* **Obsah**:
  - `2026-10-02_hybrid_attack_bcnn_250iter.png` (250 iterácií na BenchmarkCNN).
  - `2026-10-02_printable_patch_sheet_arcface.png` (optimalizácia na ArcFace).
  - `2026-10-02_printable_patch_sheet_bcnn.png` (optimalizácia na BenchmarkCNN).
  - `2026-10-02_printable_patch_sheet_last.png` (prvý zložený hárok s páskou a 3 bodkami).

### 2. [`2026-10-25_master_test_sheet/`](file:///home/kozel/fiit/ING/diplomka/face-recognition-adversarial/printable_sheets/2026-10-25_master_test_sheet/) (25. október 2026)
* **Pôvod**: Vygenerované cez `generate_master_testing_sheet.py` o 23:00 pred prvou fyzickou tlačou.
* **Obsah**:
  - [`2026-10-25_master_test_sheet_A4.pdf`](file:///home/kozel/fiit/ING/diplomka/face-recognition-adversarial/printable_sheets/2026-10-25_master_test_sheet/2026-10-25_master_test_sheet_A4.pdf)
  - [`2026-10-25_master_test_sheet_A4.png`](file:///home/kozel/fiit/ING/diplomka/face-recognition-adversarial/printable_sheets/2026-10-25_master_test_sheet/2026-10-25_master_test_sheet_A4.png)
  - *Obsahuje*: Športovú pásku, lícne hydrokoloidné nálepky a bradovú nálepku s vystrihovacími obrysmi.

### 3. [`2026-11-01_univerzalny_harok/`](file:///home/kozel/fiit/ING/diplomka/face-recognition-adversarial/printable_sheets/2026-11-01_univerzalny_harok/) (1. november 2026)
* **Pôvod**: Vygenerované 1. 11. o 20:30 po nafotení čelnej referencie.
* **Obsah**:
  - [`2026-11-01_A4_1Strana_Vsetky_4_Tiery_300DPI.pdf`](file:///home/kozel/fiit/ING/diplomka/face-recognition-adversarial/printable_sheets/2026-11-01_univerzalny_harok/2026-11-01_A4_1Strana_Vsetky_4_Tiery_300DPI.pdf)
  - *Obsahuje*: Všetky 4 stupne (Tier 1 až 4) na jednej strane A4 vedľa seba.

### 4. [`2026-11-07_prva_generacia/`](file:///home/kozel/fiit/ING/diplomka/face-recognition-adversarial/printable_sheets/2026-11-07_prva_generacia/) (7. november 2026)
* **Pôvod**: Pôvodná séria 4 samostatných hárkov zo soboty 7. 11. (19:46 – 19:52), z ktorej si reálne vystrihoval a lepil Tier 1 a Tier 3 na tvár pred kameru.
* **Obsah**: Tier 1 až Tier 4 samostatné PDF a PNG.

### 5. [`2026-11-08_usporne_3_sady/`](file:///home/kozel/fiit/ING/diplomka/face-recognition-adversarial/printable_sheets/2026-11-08_usporne_3_sady/) (8. november 2026 ráno)
* **Pôvod**: Ranné experimenty (00:37 – 01:08) s úspornou tlačou pre Canon PIXMA TS3450 (64 mm Large veľkosť na 32 % strany A4, 3 sady).
