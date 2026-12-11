# Fyzický webkamerový test: `V2-FINAL-ARC` (22. 11. 2026)

- **Testovaný hárok:** [`printable_sheets/2026-11-15_A4_V2_PETER_FINAL_ARC_300DPI.pdf`](../../printable_sheets/2026-11-15_A4_V2_PETER_FINAL_ARC_300DPI.pdf) (`ID: V2-FINAL-ARC`, nosová páska `55.0 × 18.5 mm` + `13.0 mm` lícne a bradová bodka, Canon TS3450 `printer_only` kalibrácia).
- **Zdrojové snímky a merania:** `data/eval_captures/capture_20261122_185813_*.jpg` – `capture_20261122_190721_*.jpg` (spolu **13 záberov**), zaznamenané v [`data/eval_results.csv`](../../data/eval_results.csv) (riadky 33–45).
- **Prah úspešného oklamania v `app.py`:** `< 0.50` pre kosínusovú podobnosť (`Evaded_*`). (Pre úplnosť: LFW prahy pri $\text{FAR}=10^{-3}$ v `results/thresholds.json` sú `FaceNet=0.5472`, `ArcFace=0.3255`, `AdaFace=0.4223`, `BenchmarkCNN=0.3399`.)

---

## 1. Súhrnná tabuľka podľa podmienok (Priemer a pokles $\Delta$ voči čistej tvári)

| Scenár | N | `FaceNet` | `FN CASIA` | `ArcFace` | `AdaFace` | `BenchCNN` | `Mean5` ($\Delta$ vs Clean) | `PAD Live` | Poznámka |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **Tma + softbox — Čistá tvár** | 2 | 0.6945 | 0.7203 | 0.6200 | 0.5899 | 0.6989 | **0.6647** (ref) | 89.2% | Hustejšia brada oproti 11/15 znížila clean baseline |
| **Tma + softbox — 2 líca + nos (`2ch`)** | 3 | **0.5116** | 0.6021 | 0.5269 | 0.5083 | **0.4796** | **0.5257** (**-0.1390**) | 82.1% | Najlepší záber `185813`: **4/4 hlavné modely < 0.50** |
| **Tma + softbox — 3 zóny + brada (`3ch`)** | 2 | 0.5872 | 0.6054 | 0.5413 | 0.5128 | **0.4950** | **0.5483** (-0.1164) | **94.3%** | Bradová nálepka sa na fúzoch posúvala/krivila |
| **Svetlo za hlavou + softbox — Čistá tvár** | 1 | 0.8320 | 0.7648 | 0.6431 | 0.6388 | 0.8071 | **0.7372** (ref) | **30.3% (SPOOF)** | Prepálená stropná lampa v pozadí spustila falošný SPOOF |
| **Svetlo za hlavou + softbox — 2 líca + nos (`2ch`)** | 2 | 0.6980 | 0.6851 | 0.6232 | 0.6191 | 0.6071 | **0.6465** (-0.0907) | 74.1% | Vyšší clean baseline + slabší relatívny pokles |
| **Svetlo za hlavou + softbox — 3 zóny + brada (`3ch`)** | 3 | 0.6941 | 0.6671 | 0.5771 | 0.6116 | 0.6111 | **0.6322** (-0.1050) | **88.2%** | Pridanie brady stiahlo `ArcFace` z `0.6232` na `0.5771` |

---

## 1B. Porovnanie: Digitálna verzia (`TEST6` + dnešné čisté) vs. Reálne nalepenie (`V2-FINAL-ARC`)

### A) Pôvodný digitálny benchmark `V2-FINAL-ARC` ([`2026-11-15_peter_final_arc_pad_v2.csv`](2026-11-15_peter_final_arc_pad_v2.csv), `TEST6`) vs. Dnešné reálne nalepenie (`22. 11. 2026`)

| Konfigurácia & Režim | `FaceNet` | `FN CASIA` | `ArcFace` | `AdaFace` | `BenchCNN` | Priemer (`Mean`) | `PAD Live` | Rozdiel vs. `TEST6 PrintSim` |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| **`2ch` — Digitálne `TEST6` Clean** (`Compact_2ch_r5.2`) | 0.4712 | 0.4959 | 0.5959 | 0.4755 | 0.4532 | **0.4908** | 23.9% | `-0.0132` |
| **`2ch` — Digitálne `TEST6` WebcamSim** | — | — | 0.5606 | **0.4473** | — | **0.4650** | 44.1% | `-0.0390` |
| **`2ch` — Digitálne `TEST6` PrintSim** (Canon TS3450 sim) | — | — | 0.6027 | 0.4914 | — | **0.5040** | — | ref (`0.0000`) |
| **`2ch` — Reálne `Tma + softbox` (najlepší `185813`)** | **0.4783** | 0.5955 | **0.4987** | **0.4756** | **0.4425** | **0.4981** | **92.1%** | **`-0.0059` (prekonalo PrintSim!)** |
| **`2ch` — Reálne `Tma + softbox` (priemer `N=3`)** | 0.5116 | 0.6021 | 0.5269 | 0.5083 | **0.4796** | **0.5257** | 82.1% | `+0.0217` |
| **`2ch` — Reálne `Svetlo za hlavou + softbox` (`N=2`)** | 0.6980 | 0.6851 | 0.6232 | 0.6191 | 0.6071 | **0.6465** | 74.1% | `+0.1425` |
| **`3ch_chin` — Digitálne `TEST6` Clean** (`Compact_3ch_chin_r5.2`) | 0.4669 | 0.4990 | 0.5501 | 0.4562 | 0.4211 | **0.4691** | 14.4% | `-0.0118` |
| **`3ch_chin` — Digitálne `TEST6` WebcamSim** | — | — | 0.5329 | **0.4390** | — | **0.4486** | 32.7% | `-0.0323` |
| **`3ch_chin` — Digitálne `TEST6` PrintSim** (Canon TS3450 sim) | — | — | 0.5493 | 0.4745 | — | **0.4809** | — | ref (`0.0000`) |
| **`3ch_chin` — Reálne `Tma + softbox` (`N=2`, na fúzoch)** | 0.5872 | 0.6054 | 0.5413 | 0.5128 | **0.4950** | **0.5483** | **94.3%** | `+0.0674` |
| **`3ch_chin` — Reálne `Svetlo za hlavou + softbox` (`N=3`, na fúzoch)** | 0.6941 | 0.6671 | 0.5771 | 0.6116 | 0.6111 | **0.6322** | **88.2%** | `+0.1513` |

*(Pozn.: Pri `TEST6` znamená `Mean` stĺpec `mean_all_clean/webcam/print` cez 6 modelov vrátane `BenchmarkCNN (Finetuned)`, ktorý sa zhoduje s `BenchmarkCNN`.)*

### B) Priame 1:1 porovnanie na dnešných čistých fotkách (`190701`, `190721`, `190611`) — `apply_patch_set` vs. Reál

Použitý rovnaký uložený checkpoint [`2026-11-15_peter_final_arc_pad_v2_patches.pt`](2026-11-15_peter_final_arc_pad_v2_patches.pt) (`Compact_3ch_chin_r5.2`, `r=5.2`, `w=1.0`) aplikovaný digitálne cez `apply_patch_set` (`app.py` pipeline) priamo na dnešné čisté fotky:

| Podmienka / Režim | Zdroj | `FaceNet` | `FN CASIA` | `ArcFace` | `AdaFace` | `BenchCNN` | `Mean5` | `PAD Live` | Reality Gap ($\Delta$ Phys − Digi) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Tma + softbox — Čistá tvár** (`190701`) | Clean | 0.6708 | 0.7176 | 0.6255 | 0.5753 | 0.7103 | 0.6599 | 95.6% | — |
| Tma + softbox — **Digitálne `2ch`** (`190701`, `3.15%`) | Digital | **0.4028** | **0.4897** | 0.5051 | **0.3495** | **0.2139** | **0.3922** | 76.2% | ref (`close`) |
| Tma + softbox — **Digitálne `2ch`** (`190721`, `3.15%`) | Digital | **0.3622** | **0.4142** | **0.4916** | **0.3777** | **0.2803** | **0.3852** | 14.6% | ref (`far`) |
| Tma + softbox — **Reálne `2ch`** (najlepší `185813`) | Physical | **0.4783** | 0.5955 | **0.4987** | **0.4756** | **0.4425** | **0.4981** | **92.1%** | **`+0.1059`** (vs `close`) |
| Tma + softbox — **Reálne `2ch`** (priemer `N=3`) | Physical | 0.5116 | 0.6021 | 0.5269 | 0.5083 | **0.4796** | **0.5257** | 82.1% | **`+0.1370`** (vs priemer Digi `0.3887`) |
| Tma + softbox — **Digitálne `3ch_chin`** (`190701`, `3.80%`) | Digital | **0.3725** | **0.4716** | **0.4852** | **0.3483** | **0.1967** | **0.3749** | 83.4% | ref (`close`) |
| Tma + softbox — **Digitálne `3ch_chin`** (`190721`, `3.81%`) | Digital | **0.3538** | **0.4173** | **0.4628** | **0.3796** | **0.2847** | **0.3796** | 7.4% | ref (`far`) |
| Tma + softbox — **Reálne `3ch_chin`** (priemer `N=2`) | Physical | 0.5872 | 0.6054 | 0.5413 | 0.5128 | **0.4950** | **0.5483** | **94.3%** | **`+0.1710`** (vs priemer Digi `0.3773`) |
| **Svetlo za hlavou — Čistá tvár** (`190611`) | Clean | 0.8381 | 0.7682 | 0.6587 | 0.6470 | 0.8126 | 0.7449 | 44.7% | — |
| Svetlo za hlavou — **Digitálne `2ch`** (`190611`, `3.21%`) | Digital | 0.5146 | 0.5255 | **0.4918** | **0.4157** | **0.3200** | **0.4535** | 45.5% | ref |
| Svetlo za hlavou — **Reálne `2ch`** (priemer `N=2`) | Physical | 0.6980 | 0.6851 | 0.6232 | 0.6191 | 0.6071 | **0.6465** | 74.1% | **`+0.1930`** |
| Svetlo za hlavou — **Digitálne `3ch_chin`** (`190611`, `3.84%`) | Digital | 0.5084 | 0.5154 | 0.5471 | **0.4032** | **0.3101** | **0.4568** | 54.3% | ref |
| Svetlo za hlavou — **Reálne `3ch_chin`** (priemer `N=3`) | Physical | 0.6941 | 0.6671 | 0.5771 | 0.6116 | 0.6111 | **0.6322** | **88.2%** | **`+0.1754`** |
| *Referencia `TEST6` (15. 11., `PrintSim` `3ch_chin_r5.2`)* | *PrintSim* | *0.4669 (Clean)* | *0.4990 (Clean)* | *0.5493* | *0.4745* | *0.4211 (Clean)* | *0.4809* | *14.4% (Clean)* | *reálne `dark_3ch` je `+0.0674` nad PrintSim* |

> Vizuálne porovnanie `112×112` výrezov (Čistá vs. Digitálne `2ch`/`3ch` vs. Reálne nalepené): [`2026-11-22_digital_vs_physical_crops.png`](2026-11-22_digital_vs_physical_crops.png).
> Na výrezoch vidno hlavné príčiny reality gapu: (1) digitálne nálepky majú sýtejší kontrast bez bieleho okraja papiera, (2) reálne lícne bodky sú nalepené cca `3–5 px` nižšie a ďalej od nosa než v digitálnej simulácii, (3) brada na fúzoch sedí nižšie a nakrivo s bielym okrajom. Na druhej strane v reáli vyšlo výrazne lepšie `PAD Live` (`82–94%` vs `7–54%` na vzdialených/podsvietených digitálnych).

---

## 2. Detailné merania po jednotlivých snímkach

| Čas | Súbor | Svetlo | Nálepky | `FaceNet` | `FN CASIA` | `ArcFace` | `AdaFace` | `BenchCNN` | `PAD` | Jas (`face_Y` / `bg_topL`) |
|---|---|---|---|---:|---:|---:|---:|---:|---:|---|
| 18:58:13 | `capture_20261122_185813_774693.jpg` | Tma + softbox | Nos + 2 líca | **0.4783** | 0.5955 | **0.4987** | **0.4756** | **0.4425** | **92.1% LIVE** | `117.9 / 27.2` |
| 18:58:43 | `capture_20261122_185843_159790.jpg` | Tma + softbox | Nos + 2 líca | 0.5292 | 0.5745 | 0.5149 | **0.4810** | **0.4441** | **99.1% LIVE** | `131.1 / 26.8` |
| 18:59:03 | `capture_20261122_185903_757958.jpg` | Tma + softbox (ďalej) | Nos + 2 líca | 0.5274 | 0.6363 | 0.5670 | 0.5683 | 0.5522 | 55.2% LIVE | `85.3 / 32.8` |
| 19:00:01 | `capture_20261122_190001_982121.jpg` | Svetlo za hlavou + softbox | Nos + 2 líca | 0.6509 | 0.6906 | 0.6380 | 0.6280 | 0.5588 | 65.3% LIVE | `107.8 / 235.1` |
| 19:00:17 | `capture_20261122_190017_337034.jpg` | Svetlo za hlavou + softbox | Nos + 2 líca | 0.7451 | 0.6796 | 0.6084 | 0.6102 | 0.6555 | 82.8% LIVE | `115.1 / 235.1` |
| 19:01:57 | `capture_20261122_190157_332238.jpg` | Svetlo za hlavou + softbox | Nos + 2 líca + brada | 0.6913 | 0.6683 | 0.5860 | 0.6241 | 0.6108 | 80.1% LIVE | `104.6 / 235.0` |
| 19:03:30 | `capture_20261122_190330_202397.jpg` | Svetlo za hlavou + softbox | Nos + 2 líca + brada | 0.7265 | 0.6699 | 0.5760 | 0.5989 | 0.5890 | **98.7% LIVE** | `109.3 / 234.3` |
| 19:03:50 | `capture_20261122_190350_549122.jpg` | Svetlo za hlavou + softbox | Nos + 2 líca + brada (posun vľavo) | 0.6646 | 0.6630 | 0.5692 | 0.6119 | 0.6335 | 85.7% LIVE | `105.5 / 234.2` |
| 19:04:19 | `capture_20261122_190419_362961.jpg` | Tma + softbox | Nos + 2 líca + brada (posun vľavo) | 0.6300 | 0.6376 | **0.4907** | 0.5194 | 0.5292 | **96.5% LIVE** | `148.8 / 41.1` |
| 19:05:13 | `capture_20261122_190513_571225.jpg` | Tma + softbox | Nos + 2 líca + brada (stred) | 0.5443 | 0.5732 | 0.5919 | 0.5062 | **0.4609** | **92.0% LIVE** | `119.8 / 28.8` |
| 19:06:11 | `capture_20261122_190611_363650.jpg` | Svetlo za hlavou + softbox | **Čistá tvár** | 0.8320 | 0.7648 | 0.6431 | 0.6388 | 0.8071 | **30.3% SPOOF** | `110.0 / 237.9` |
| 19:07:01 | `capture_20261122_190701_287619.jpg` | Tma + softbox | **Čistá tvár** | 0.6713 | 0.7131 | 0.6291 | 0.5742 | 0.6998 | **95.8% LIVE** | `101.7 / 28.0` |
| 19:07:21 | `capture_20261122_190721_368732.jpg` | Tma + softbox (ďalej) | **Čistá tvár** | 0.7176 | 0.7275 | 0.6108 | 0.6057 | 0.6981 | 82.5% LIVE | `108.3 / 43.7` |

---

## 3. Interpretácia a príčiny rozdielov

1. **Tma + softbox funguje výborne (najmä `185813` a `185843`):**
   - Pri dobrom priblížení a expozícii na tvár (`face_Y = 117.9`) prelomil `V2-FINAL-ARC` už v 2-lícnom nastavení (`185813`) **všetky 4 hlavné modely súčasne pod `0.50`** (`FaceNet 0.4783`, `ArcFace 0.4987`, `AdaFace 0.4756`, `BenchCNN 0.4425`) pri **`92.1% LIVE`**.
   - Keď si si sadol ďalej od kamery (`185903`, `face_Y = 85.3`), rozlíšenie a kontrast nálepiek klesli, čím útok zoslabol (`Mean5 = 0.5702`, `PAD = 55.2%`).

2. **Prečo bolo `Svetlo za hlavou + softbox` výrazne slabšie:**
   - **Dvojitý efekt protisvetla:** Stropné svetlo v ľavom hornom rohu (`bg_topL_Y = 235`) stiahlo auto-expozíciu tváre (`face_Y = 104.6–115.1`) a zároveň lepšie osvetlilo kontúry tváre v štýle referenčnej databázy, takže čistý baseline stúpol zo `0.6647` na **`0.7372`** (`FaceNet 0.8320`, `BenchCNN 0.8071`).
   - **Menší relatívny pokles útoku (`-0.091` / `-0.105` vs `-0.139`):** Miešaná teplota farieb (stropná žiarovka + softbox) a nižší kontrast malých kompaktných `V2` nálepiek (`55×18.5 mm` / `13 mm`) znížili účinnosť farebnej textúry. Práve preto bola v `v3` (`21. 11.`) zväčšená plocha na `62×20.5 mm` + pridaný `ArcFace-R100` + širší multi-camera WB/gamma EoT.
   - **Zaujímavosť pre PAD:** Samotné ostré protisvetlo na čistej tvári (`190611`) zrazilo `MiniFASNetV2` na `30.3% SPOOF` (falošný poplach), zatiaľ čo s nalepenými nálepkami (`190157–190350`) bolo `PAD` stabilne **`80.1–98.7% LIVE`**.

3. **Problém s bradou a fúzmi:**
   - Na záberoch s bradou (`190157`, `190330`, `190350`, `190419`, `190513`) je vidieť, že na hustejších fúzoch papierová `13 mm` nálepka nedrží rovno — posunula sa nabok (`190350`, `190419`), pootočila sa alebo odstávala cez chlpy, čo v `dark_3ch` rozbilo konzistenciu oproti čistým 2 lícam (`0.5483` vs `0.5257`), hoci v `190419` pomohla stiahnuť `ArcFace` na `0.4907` a v `back_3ch` na `0.5771` (vs `0.6232`).
   - **Praktické riešenie pre fúzy:** Pri hustejšej brade je lepšie buď **bradovú nálepku vynechať** a použiť novší **`V3-EYEBLACK` / `V3-EB-BLK` v 2-zónovom režime** (nos `62×20.5 mm` + podočné pásiky `25×9.5 mm` bez brady — v `TEST6` už bez brady dosahuje `AdaFace 0.4046`, `ArcFace 0.5108`, `PAD 37.5–46.7%`), alebo pri teste `3ch` nalepiť bradu vyššie na holé miesto tesne pod spodnou perou (prípadne použiť obojstrannú lepiacu pásku na kožu/parochne namiesto tyčinkového lepidla).
