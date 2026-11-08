# 📝 Denník experimentov a implementácie (8. november 2026)

Tento dokument zaznamenáva kľúčové zmeny, ladenia geometrie, novú matematiku lícovania a experimentálne merania vykonané dňa 8. 11. 2026 v rámci diplomovej práce.

---

## 1. 🔍 Diagnóza deformácie a zorného uhla (Pitch Tilt vs. Čelná tvár)

### Pôvodný problém:
- Používateľ upozornil na neprirodzené zobrazenie pásky v digitálnej simulácii: nosová páska bola umiestnená príliš vysoko, bola zvláštne prehnutá a farebne pôsobila vyblednuto/komprimovane.

### Nájdená príčina (Záklon hlavy dohora):
- Pôvodná snímka (`20261025_160213_813497.jpg`) mala **extrémny záklon hlavy dohora (pitch tilt smerom k stropu)**.
- Kvôli perspektívnemu skráteniu (*foreshortening*) mal nos v orezanom vstupe $112 \times 112\text{ px}$ zdanlivú dĺžku **iba 10,2 px**.
- V reálnej snímke s fyzicky nalepenou páskou (`capture_20261107_184644_844484.jpg`) sa však používateľ pozeral rovno do kamery a dĺžka nosa bola **15,4 px**! Vznikol tak nesúlad medzi tréningovým uhlom a reálnym testom.

### Riešenie:
- Aktivovaná čistá čelná fotografia z webkamery: [`data/eval_captures/capture_20261101_175438_739147.jpg`](file:///home/kozel/fiit/ING/diplomka/face-recognition-adversarial/data/eval_captures/capture_20261101_175438_739147.jpg).
- Na čelnej fotke má nos dĺžku **15,0 px** (+47 % nárast), čo na pixel presne korešponduje s reálnym záberom s páskou.

---

## 2. 🧬 Nová technológia: MediaPipe 3D Metric Landmarks + Thin-Plate Spline (TPS)

Namiesto plochej 2D afinnej projekcie sme do jadra útoku implementovali nelineárne 3D rozvinutie pásky na kožu.

### Implementácia v [`attacks/hybrid_patch.py`](file:///home/kozel/fiit/ING/diplomka/face-recognition-adversarial/attacks/hybrid_patch.py):
1. **11 kľúčových 3D anatomických bodov MediaPipe FaceMesh:**
   - Kotvy sedla nosa: `pts[195]`, `pts[197]`, `pts[5]`.
   - Kotvy nosových krídel a alárnych záhybov: `pts[196]`, `pts[419]`.
   - Maxilárne prechody k lícnym kostiam: `pts[114]`, `pts[343]`, `pts[48]`, `pts[278]`.
2. **Thin-Plate Spline (TPS) deformácia (`scipy.interpolate.Rbf`):**
   - Funkcia: `function='thin_plate'`.
   - Transverzálny 3D oblúk nosa má v skutočnosti dĺžku **30,5 px**, kým v 2D plochej projekcii len **17,4 px**.
   - TPS nelineárne ohne pásku cez chrbát nosa a natiahne krídelká na maxilu presne tak, ako sa správa fyzická elastická náplasť pri nalepení na pokožku.
3. **Výsledok:**
   - Digitálna páska sedí presne v sedle nosa (`br_195`, y=55) a krídelká siahajú presne k alárnym stenám (y=65, x=38..68).

---

## 3. 🎨 Oprava vyblednutosti a kompresie (Kontrast & Pigment Black)

- **Pigmentová čierna báza:** V [`attacks/hybrid_patch.py`](file:///home/kozel/fiit/ING/diplomka/face-recognition-adversarial/attacks/hybrid_patch.py) a [`attacks/ensemble_hybrid_patch.py`](file:///home/kozel/fiit/ING/diplomka/face-recognition-adversarial/attacks/ensemble_hybrid_patch.py) sme nastavili základnú farbu športovej pásky na hlbokú pigmentovú čiernu `[-0.68, -0.68, -0.66]`.
- **Dynamický rozsah kontrastu:** Pôvodné orezanie `[-0.98, 0.14]` splošťovalo tmavé odtiene do sivej. Rozsah bol rozšírený na `[-0.98, +0.40]`.
- **Stabilita voči webkamere:** Senzorový šumový príspevok bol zredukovaný na 5 %, vďaka čomu sa pri JPEG kompresii a prenose obrazu nerozpadajú jemné prechody na matné artefakty.

---

## 4. 📊 Výsledky testu všetkých 4 tierov na čelnej tvári

Spustený komplexný ensemble test (AdaFace + ArcFace + MiniFASNetV2 PAD, 60 iterácií):

| Tier | Štýl pásky a popis | AdaFace (prah < 0.50) | ArcFace (prah < 0.50) | PAD Liveness | Stav prelomenia |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **Pôvodná tvár** | Čistá tvár bez pásky | **0.7052** | **0.7099** | 95.0 % | Bežný stav (100 % zhoda) |
| **Tier 1** | Plné RGB (čisté bez loga) | **0.4688** | **0.5084** | 98.8 % | **PRELOMENÝ** |
| **Tier 2** | Čierna športová (čistá bez loga) | **0.3409** | **0.4312** | 85.2 % | **HLBOKO PRELOMENÝ** (najnižšie skóre) |
| **Tier 3** | Plné RGB + Biele logo | **0.4389** | **0.4881** | 98.5 % | **PRELOMENÝ** |
| **Tier 4** | **Čierna športová + Biele logo** | **0.3737** | **0.4917** | 81.3 % | **HLBOKO PRELOMENÝ (ISTOTA)** |

Vizuálny banner: [`results/2026-11-08_porovnanie_4_tierov_na_tvari.png`](file:///home/kozel/fiit/ING/diplomka/face-recognition-adversarial/results/2026-11-08_porovnanie_4_tierov_na_tvari.png).

---

## 5. 🖨️ Tlačové hárky A4: Striktne 2 sady (Hlavná + Rezerva)

- V `generate_printable_sheet` v [`attacks/hybrid_patch.py`](file:///home/kozel/fiit/ING/diplomka/face-recognition-adversarial/attacks/hybrid_patch.py) bol upravený parameter `max_sets = 2`.
- Prebytočná 3. sada bola kompletne odstránená.
- Všetky 4 tlačové hárky boli nanovo vygenerované v rozlíšení 300 DPI s kalibračnou 50,0 mm ryskou:
  1. [`printable_sheets/2026-11-08_A4_TIER1_PLNE_RGB_bez_loga_CanonTS3450.pdf`](file:///home/kozel/fiit/ING/diplomka/face-recognition-adversarial/printable_sheets/2026-11-08_A4_TIER1_PLNE_RGB_bez_loga_CanonTS3450.pdf)
  2. [`printable_sheets/2026-11-08_A4_TIER2_Sportova_Cierna_bez_Loga.pdf`](file:///home/kozel/fiit/ING/diplomka/face-recognition-adversarial/printable_sheets/2026-11-08_A4_TIER2_Sportova_Cierna_bez_Loga.pdf)
  3. [`printable_sheets/2026-11-08_A4_TIER3_RGB_s_Logom.pdf`](file:///home/kozel/fiit/ING/diplomka/face-recognition-adversarial/printable_sheets/2026-11-08_A4_TIER3_RGB_s_Logom.pdf)
  4. [`printable_sheets/2026-11-08_A4_TIER4_ISTOTA_Cierna_s_Logom_CanonTS3450.pdf`](file:///home/kozel/fiit/ING/diplomka/face-recognition-adversarial/printable_sheets/2026-11-08_A4_TIER4_ISTOTA_Cierna_s_Logom_CanonTS3450.pdf)

---

## 6. 🏆 Finálny záver pre fyzickú tlač („ISTOTA“)

- **Odporúčaný súbor na tlač:** [`2026-11-08_A4_TIER4_ISTOTA_Cierna_s_Logom_CanonTS3450.pdf`](file:///home/kozel/fiit/ING/diplomka/face-recognition-adversarial/printable_sheets/2026-11-08_A4_TIER4_ISTOTA_Cierna_s_Logom_CanonTS3450.pdf).
- **Dôvod:**
  - Hlboký čierny pigment pohlcuje zrkadlový odlesk chrbta nosa (potlačí AdaFace na 0.3737 a ArcFace na 0.4917).
  - Biele logo dodáva náplasti autentický vzhľad športového/zdravotníckeho produktu (Breathe Right), takže nevzbudzuje podozrenie u obsluhy a prechádza cez detektor živosti (81.3 % LIVE).


---

## 7. 🔄 Aktualizácia 14. – 15. 11. 2026: Reálne webkamerové testy (Pitch), zjednotená 3D geometria & Multi-identitný Orchestrátor

### 7.1 Reálne webkamerové merania (`data/eval_captures/capture_20261114_*.jpg`, `data/eval_results.csv`)
| Záber | Podmienky / Pitch | `FaceNet` | `FN (CASIA)` | `ArcFace` | `AdaFace` | `BenchCNN` | `PAD LIVE` | Poznámka |
|---|---|---:|---:|---:|---:|---:|---:|---|
| `capture_20261114_222835_798569.jpg` | Tma + monitor (mierny záklon) | `0.5829` | `0.5542` | **`0.4643`** (EVADED) | `0.5764` | **`0.4760`** (EVADED) | **`86.5 %`** | 2 zo 4 rodín prelomené naživo |
| `capture_20261114_224208_173993.jpg` | Neutrálny pitch | `0.5633` | `0.6015` | `0.5577` | `0.5710` | **`0.4560`** (EVADED) | **`85.8 %`** | Stabilný pokles naprieč všetkými modelmi |
| `capture_20261114_224253_373104.jpg` | Nižší pitch (bližšie ku kamere) | **`0.4511`** (< 0.50) | `0.5014` | `0.5347` | `0.6063` | **`0.4463`** (EVADED) | **`88.0 %`** | Nižší pitch posunul FaceNet hlboko pod 0.50 |

### 7.2 Odstránenie TPS split-brainu & 100 % všeobecná 3D X-Z projekcia nosa
- Pôvodná `scipy.interpolate.Rbf(..., function='thin_plate')` bola nahradená **jednotnou 3D priečnou oblúkovou projekciou** (`_chain_xz_len`, `cos_wall_l/r` voči empirickej frontálnej referencii `0.62`, dynamický pokles na alárne krídla `arch_drop_l/r`, rozšírená `CANONICAL_NOSE_TRIANGLES`, kotva `0.50*pts[195] + 0.50*pts[5]`) v [`attacks/nasal_strip_patch.py`](file:///home/kozel/fiit/ING/diplomka/face-recognition-adversarial/attacks/nasal_strip_patch.py) a [`attacks/hybrid_patch.py`](file:///home/kozel/fiit/ING/diplomka/face-recognition-adversarial/attacks/hybrid_patch.py).
- Do [`attacks/constellation_patch.py`](file:///home/kozel/fiit/ING/diplomka/face-recognition-adversarial/attacks/constellation_patch.py) doplnený 224×224 bikubický retry pre MediaPipe FaceLandmarker (rieši detekciu napr. na `Kofi_Annan_0001`).
- Vizuálna verifikácia na všetkých 5 identitách + porovnanie proti `22:28:35` / `22:42:08` / `22:42:53`: [`results/2026-11-14_phase1_3d_nose_fit_comparison.png`](file:///home/kozel/fiit/ING/diplomka/face-recognition-adversarial/results/2026-11-14_phase1_3d_nose_fit_comparison.png).

### 7.3 Nové výsledky a tlačové A4 hárky (300 DPI s ID štítkami)
- **Full-Yaw hranica oklúzie:** `Iter3_bottleneck_tuned` (`cheeks_chin_glabella`, `8.6 %`) a `K4_universal_multi_id` (`8.6 %`) prelomili **všetkých 6 modelov súčasne pod `0.50`** (`worst=ArcFace 0.477` clean / `0.450` webcam, `PAD=76.1 %`).
- **Frontal Acceptance Cone (`|yaw| <= 0.22`) `2_cheeks` Stealth Pareto:** vyexportované nové 300 DPI A4 hárky s výraznými ID značkami (`ID: A-2CH-RGB`, `ID: B-2CH-CARB`, `ID: C-2CH-BLK`, `ID: D-2CH-SKIN`, `ID: A-2CH-WIDE` + kombinovaný hárok `2026-11-14_A4_KOMBINOVANY_VSETKY_4_TIERY_300DPI.pdf`) v [`printable_sheets/`](file:///home/kozel/fiit/ING/diplomka/face-recognition-adversarial/printable_sheets/) a kompletný report [`results/2026-11-14_ORCHESTRATOR_REPORT.md`](file:///home/kozel/fiit/ING/diplomka/face-recognition-adversarial/results/2026-11-14_ORCHESTRATOR_REPORT.md).


---

## 5. 🧪 Príloha 2026-11-15: Kontroly, White-Box benchmarky a BioMesh-SpecPatch v2

- **Sweep umiestnenia (`run_placement_search.py`):** Testovaných 6 pozícií (`P0`–`P5`) na 3 identitách × 6 unseen snímkach. Referenčné umiestnenie `P0_Baseline_Malar_Opt` (`0.50*pts[195] + 0.50*pts[5]` + malárne líca) porazilo všetkých 5 alternatív (`mean=0.4563`, `PAD=90.86%`, `webcam_worst=0.5143` vs `0.4849–0.5224`).
- **Pasívne kontroly & White-Box (`run_controls_and_whitebox.py`):**
  - Pri 4.6 % oklúzii (`2_cheeks`) majú neoptimalizované pásky priemer `0.622–0.714` (`A2_Plain_White_2ch` navyše zhodí PAD na `16.9 %` SPOOF). Náš `Tier_B` pri rovnakej ploche 4.6 % dosahuje `0.546` (`PAD 73.5 %`).
  - V čistom single-target white-boxe (4.6 %, bez PAD) dosiahne útok na `FaceNet` **0.237 (ASR 93.3 %)**, na `AdaFace` **0.481 (53.3 %)** a na `ArcFace` **0.564 (16.7 %)** (pri 9.2 % `4_zones` klesá white-box `ArcFace` na **0.452 / ASR 80.0 %**). Single-target white-box takmer netransferuje na ostatné modely, zatiaľ čo náš univerzálny `K4` znižuje skóre naprieč všetkými 6 modelmi (`mean=0.473`).
- **BioMesh-SpecPatch v2 (`run_v2_upgrade_benchmark.py`):**
  - Kombinácia `logo_mask=None`, `pad_weight=0.95`, per-image `gallery_centroids` + `impostor_centroids`, 2-fázového optimalizátora `sign_adam`, `eot_batch=15–18` a `init_mode='illusion'` znížila pri 4.6 % (`V2_2cheeks_universal`) celkový priemer naprieč všetkými 6 modelmi z `0.573` (`Tier_A`) / `0.546` (`Tier_B`) na **`0.522`** (`Webcam 0.507`, `FaceNet 0.498 / 50 % ASR`, `FN CASIA 0.423`), pričom PAD skóre dokonca stúplo na **`81.2 %`**.
  - Univerzálny 5-ID patch (`0.522`) porazil aj per-ID špecializovaný patch (`0.553`), pretože rôznorodosť 20 tvárí bráni pretrénovaniu na 4 tréningové zábery. Pri `V2_4zones_universal` (9.2 %) klesol aj `ArcFace` pod prah na **`0.498` (53 % ASR)**.
  - Vyexportovaný nový 300 DPI hárok: `printable_sheets/2026-11-15_A4_V2_2CHEEKS_UPGRADE_300DPI.png` + `.pdf` (`ID: V2-2CH-RGB`).
- **Osobný test na `brandajsky_peter` (`run_peter_personal_v2_benchmark.py`, 1 vs 4 vs 17 fotiek):**
  - Na 6 nevidených fotkách `brandajsky_peter` dosiahol **1-fotkový režim `app.py` (`V2_Peter_1photo`)** `mean=0.553` (webcam `0.527`, oproti pasívnej čiernej páske `0.621` a čistej tvári `0.753`).
  - Pridaním vlastných fotiek osoby (`4` → `17` fotiek) klesol osobný útok monotónne: `0.553` (`1` fotka) → `0.533` (`4` fotky) → **`0.503`** (`17` fotiek, `AdaFace 0.487 / 67 % ASR`, webcam **`0.480`**), čím porazil aj univerzálny 5-ID patch (`0.530`). Wide verzia (`4.8 %`) klesla až na **`0.446`** (webcam **`0.428`**).
  - Osobný 300 DPI hárok: `printable_sheets/2026-11-15_A4_V2_PETER_PERSONAL_300DPI.png` + `.pdf` (`ID: V2-PETER-2CH`).
  - [app.py](file:///home/kozel/fiit/ING/diplomka/face-recognition-adversarial/app.py) aktualizovaný na `BioMesh-SpecPatch v2` pri zachovaní 1-fotkového vstupu (`sign_adam`, `eot_batch=12`, `init_mode='illusion'`, `ti_kernel=5`, `pad_weight=0.95`, `impostor_weight=0.55`, automatický impostor aj pre nové tváre mimo galérie).
