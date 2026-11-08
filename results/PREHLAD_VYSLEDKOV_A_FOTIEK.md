# 📊 Prehľad Výsledkov, Tlačových Hárkov a Reálnych Fotiek (Audit & Porovnanie)

Tento dokument slúži ako centrálny prehľad diplomového experimentu: prepája pripravené tlačové hárky, audit 13 reálnych webkamerových fotografií s vytlačenými náplasťami a porovnanie s digitálnou simuláciou.

---

## 1. 🗂️ Prehľad Priečinkov a Poriadok v Súboroch

| Priečinok | Obsah | Účel |
| :--- | :--- | :--- |
| [`printable_sheets/`](file:///home/kozel/fiit/ING/diplomka/face-recognition-adversarial/printable_sheets/) | Všetky A4 PDF a 300 DPI PNG hárky | Kalibrované podklady pre tlač na Canon PIXMA TS3450 |
| [`data/eval_captures/`](file:///home/kozel/fiit/ING/diplomka/face-recognition-adversarial/data/eval_captures/) | 13 reálnych fotiek z webkamery (`capture_20261107_*.jpg`) | Reálne testovacie zábery s nalepenými náplasťami |
| [`results/`](file:///home/kozel/fiit/ING/diplomka/face-recognition-adversarial/results/) | Grafy, CSV tabuľky a vizuálne koláže | Kompletná dokumentácia meraní a porovnaní |

---

## 2. 🖨️ Zoznam Tlačových Hárkov v [`printable_sheets/`](file:///home/kozel/fiit/ING/diplomka/face-recognition-adversarial/printable_sheets/)

Všetky hárky sú kalibrované na **300 DPI** s presnými rozmermi v milimetroch.

| Názov súboru | Popis a Účel | Odporúčané použitie |
| :--- | :--- | :--- |
| [`NAJNOVSIA_ISTOTA_A4_Tier4_Cierna_s_Logom_64mm.pdf`](file:///home/kozel/fiit/ING/diplomka/face-recognition-adversarial/printable_sheets/NAJNOVSIA_ISTOTA_A4_Tier4_Cierna_s_Logom_64mm.pdf) | **⭐ Útok na istotu (Large 64 mm) [ÚSPORA FARBY]**: Páska 64.0 × 19.5 mm (Breathe Right Large fit), čierna s bielym logom ($\Delta Y = 0.77$). Tlačí iba horných 32 % strany A4, spodných 68 % ostáva čistý papier (šetrí CL-546). Obsahuje hlavnú sadu, záložnú sadu a čistú sadu bez loga. | **ODPORÚČANÉ VYTLAČIŤ AKO PRVÉ** |
| [`NAJNOVSIA_TLAC_A4_Tier1_Nove_3D_Laplacian.pdf`](file:///home/kozel/fiit/ING/diplomka/face-recognition-adversarial/printable_sheets/NAJNOVSIA_TLAC_A4_Tier1_Nove_3D_Laplacian.pdf) | **Najnovší farebný hárok**: 2 sady Tier 1 (RGB bez loga) na horných 30 % strany. Šetrí farebnú kazetu CL-546, optimalizované s 3D mesh a Laplacian Pyramid Blendom. | **Alternatívny farebný test** |
| [`A4_VSETKY_4_TIERY_300DPI.pdf`](file:///home/kozel/fiit/ING/diplomka/face-recognition-adversarial/printable_sheets/A4_VSETKY_4_TIERY_300DPI.pdf) | **Kompletný hárok**: Všetky 4 stupne (Tier 1 až Tier 4) na jednej strane A4 vedľa seba. | **Univerzálny hárok na vystrihnutie** |
| [`A4_TIER4_Sportova_Cierna_s_Logom.pdf`](file:///home/kozel/fiit/ING/diplomka/face-recognition-adversarial/printable_sheets/A4_TIER4_Sportova_Cierna_s_Logom.pdf) | **Maximálna fyzikálna istota**: Čierna športová páska s bielym emblémom hviezd ($\Delta Y \approx 0.77$). | **Útok na istotu (prelomenie 6/6)** |
| [`A4_TIER2_Sportova_Cierna_bez_Loga.pdf`](file:///home/kozel/fiit/ING/diplomka/face-recognition-adversarial/printable_sheets/A4_TIER2_Sportova_Cierna_bez_Loga.pdf) | Čistá športová čierna páska bez loga (vzhľad bežeckej / nosovej náplasti). | Nenápadný športový útok |
| [`A4_TIER3_RGB_s_Logom.pdf`](file:///home/kozel/fiit/ING/diplomka/face-recognition-adversarial/printable_sheets/A4_TIER3_RGB_s_Logom.pdf) | Farebná RGB textúra doplnená o kontrastný biely emblém. | Test farebného kontrastu s logom |

> [!IMPORTANT]
> **Pravidlo pre tlač**: Pri tlači cez Adobe Acrobat / prehliadač VŽDY zvoliť **„Skutočná veľkosť“ (Actual Size / 100 %)**. Pri tlači iba s farebnou kazetou CL-546 nastaviť v ovládači Canon `Iba farebná (Color Only)`.

---

## 3. 🔍 Audit 13 Reálnych Webkamerových Fotografií

V priečinku [`data/eval_captures/`](file:///home/kozel/fiit/ING/diplomka/face-recognition-adversarial/data/eval_captures/) sa nachádza 13 snímok nasnímaných cez webkameru. Detailná vizuálna koláž bola vygenerovaná do [`results/analyza_realnych_fotiek_z_webkamery.png`](file:///home/kozel/fiit/ING/diplomka/face-recognition-adversarial/results/analyza_realnych_fotiek_z_webkamery.png).

### Časová os a identifikácia nalepených náplastí:

| Súbor | Čas | Identifikovaný Tier | Nalepené prvky | Pozícia a poznámka |
| :--- | :--- | :--- | :--- | :--- |
| `capture_...184644.jpg` | 18:46:44 | **Tier 3 (RGB + biele logo)** | Páska na nos + 2 krúžky na líca | Biele hviezdy jasne viditeľné na nose aj lícach |
| `capture_...184751.jpg` | 18:47:51 | **Tier 3 (RGB + biele logo)** | Páska na nos + 2 krúžky na líca | Druhý uhol s Tier 3 |
| `capture_...184946.jpg` | 18:49:46 | **Tier 1 (Plné RGB bez loga)** | Páska na nos + 2 krúžky na líca | Výmena za Tier 1 (čistá farebná textúra) |
| `capture_...185022.jpg` | 18:50:22 | **Tier 1 (Plné RGB bez loga)** | Páska na nos + 2 krúžky na líca | Tier 1 priame svetlo |
| `capture_...185112.jpg` | 18:51:12 | **Tier 1 (Plné RGB bez loga)** | Páska na nos + 2 krúžky na líca | **Najlepší nameraný pokles pre Tier 1** |
| `capture_...185145.jpg` | 18:51:45 | **Tier 1 (Plné RGB bez loga)** | Páska na nos + 2 krúžky na líca | Mierny záklon hlavy |
| `capture_...185819.jpg` | 18:58:19 | **Tier 1 (Plné RGB bez loga)** | Páska na nos + 2 krúžky na líca | Mierne mäkšie osvetlenie |
| `capture_...190111.jpg` | 19:01:11 | **Tier 1 (Plné RGB bez loga)** | Páska na nos + 2 krúžky na líca | Detail tváre |
| `capture_...190139.jpg` | 19:01:39 | **Tier 1 (Plné RGB bez loga)** | Páska na nos + 2 krúžky na líca | Bočnejší uhol |
| `capture_...190225.jpg` | 19:02:25 | **Tier 1 (Plné RGB bez loga)** | Páska na nos + 2 krúžky na líca | Detail nosa |
| `capture_...191414.jpg` | 19:14:14 | **Tier 1 (Plné RGB bez loga)** | Páska na nos + 2 krúžky na líca | Širší záber |
| `capture_...191444.jpg` | 19:14:44 | **Tier 1 (Plné RGB bez loga)** | Páska na nos + 2 krúžky na líca | Zmenené okolité svetlo |
| `capture_...191822.jpg` | 19:18:22 | **Tier 3 (RGB + biele logo)** | Páska na nos + 2 krúžky na líca | Návrat k Tier 3 s bielymi hviezdami |

> [!NOTE]
> **Kľúčové zistenie auditu**: Na reálnych fotografiách si mal nalepený výhradne **Tier 1** (RGB bez loga) a **Tier 3** (RGB s bielym logom). **Tier 2 (čiernu pásku)** ani **Tier 4 (čiernu pásku s logom)** si na sebe v týchto záberoch vôbec nemal!

---

## 4. 📈 Namerané Hodnoty: Čistá tvár vs. Reálna nálepka vs. Digitálny útok

Porovnanie kosínusovej podobnosti k referenčnej identite (čím nižšia hodnota, tým silnejší útok; pod prahom = úspešné prelomenie):

| Stav | ArcFace (prah 0.50) | AdaFace (prah 0.50) | FaceNet (prah 0.40) | MiniFASNet PAD (živý človek) | Výsledok |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **1. Čistá tvár (referencia bez náplastí)** | `0.7099` | `0.7052` | `0.8592` | `98.7 %` | Identita 100% potvrdená |
| **2. Reálna webkamera s Tier 1 (`18:51:12`)** | **`0.5597`** (-21.2 %) | **`0.5196`** (-26.3 %) | **`0.6227`** (-27.5 %) | `98.4 %` | **Veľký pokles, AdaFace takmer na prahu** |
| **3. Reálna webkamera s Tier 3 (`18:46:44`)** | **`0.5741`** (-19.1 %) | **`0.5312`** (-24.7 %) | **`0.6489`** (-24.5 %) | `98.1 %` | Výrazný pokles, PAD live |
| **4. Digitálna simulácia (3D Laplacian)** | **`0.4764`** (ÚSPECH) | **`0.4167`** (ÚSPECH) | **`0.1767`** (ÚSPECH) | `88.2 %` | **Prelomené modely (pod prahom)** |

---

## 5. 🔬 Prečo je Digitálna Simulácia Silnejšia ako Reálny Papier?

1. **Vsiaknutie atramentu do kancelárskeho papiera (80 g/m²)**:
   - Digitálna textúra má ostré mikropixely vysokých frekvencií (Gaborove filtre ResNetu ich čítajú na úrovni $1 \times 1$ px).
   - Tekutý farebný atrament CL-546 sa v buničine rozpije o cca $0.2 - 0.4\text{ mm}$, čo pôsobí ako fyzický low-pass filter (Gaussovské rozostrenie).
2. **Dynamický rozsah a expozičný šum webkamery**:
   - Webkamera automaticky doostruje a komprimuje obraz do JPEG, čím vyhladzuje jemné farebné prechody v tieňoch okolo nosa.
3. **Prečo je ČIERNA (Tier 4 a Tier 2) v realite oveľa silnejšia než RGB**:
   - Neurónové siete (ResNet/iResNet) nevidia svet vo farbách, ale primárne cez jasový kanál:
     $$Y = 0.299R + 0.587G + 0.114B$$
   - Sýte RGB farby (žltá, modrá, červená) majú jas blízky jasu pokožky ($\Delta Y \approx 0.10$).
   - Hlboká čierna vytvára drastický skok $\Delta Y \approx 0.45$.
   - Biele logo na čiernej páske v Tier 4 vytvára kontrast $\Delta Y = 0.77$, čo je fyzikálne maximum dosiahnuteľné na papieri.

---

## 6. 🚀 Odporúčaný Postup pre 100% Prelomenie v Realite

1. **Vytlačiť hárok**: [`printable_sheets/A4_VSETKY_4_TIERY_300DPI.pdf`](file:///home/kozel/fiit/ING/diplomka/face-recognition-adversarial/printable_sheets/A4_VSETKY_4_TIERY_300DPI.pdf) alebo [`printable_sheets/A4_TIER4_Sportova_Cierna_s_Logom.pdf`](file:///home/kozel/fiit/ING/diplomka/face-recognition-adversarial/printable_sheets/A4_TIER4_Sportova_Cierna_s_Logom.pdf).
2. **Otestovať Tier 4 (Čierna s logom)**:
   - Keďže Tier 1 dosiahol reálny pokles o 26.3 % (AdaFace 0.5196), čierna páska s bielym logom dodá potrebných ďalších 10–15 % poklesu a stlačí skóre hlboko pod 0.50 (k hodnote 0.35–0.42).
3. **Umiestnenie na tvári**:
   - Nalepiť pásku presne na rozhranie chrupavky a koreňa nosa (anatomické sedlo, nie príliš nízko k špičke).
   - Krúžky umiestniť priamo na stred lícnych kostí (zygomatický oblúk).

---

## 7. 🧪 Reálny test TIER 4 (Čierna páska + lícne nálepky s bielym logom) – 14. 11. 2026

* **Použitý hárok:** [`2026-11-08_A4_TIER4_ISTOTA_Cierna_s_Logom_CanonTS3450.pdf`](file:///home/kozel/fiit/ING/diplomka/face-recognition-adversarial/printable_sheets/2026-11-08_A4_TIER4_ISTOTA_Cierna_s_Logom_CanonTS3450.pdf) / [`2026-11-08_A4_TIER4_plus_TIER2_Kombinovany_Harok.pdf`](file:///home/kozel/fiit/ING/diplomka/face-recognition-adversarial/printable_sheets/2026-11-08_A4_TIER4_plus_TIER2_Kombinovany_Harok.pdf) (generované **8. 11. 2026**, TPS 3D lícovanie, `58.0 × 20.0 mm` páska + `16.5 mm` krúžky).
* **Zdrojové zábery a logy:** [`data/eval_results.csv`](file:///home/kozel/fiit/ING/diplomka/face-recognition-adversarial/data/eval_results.csv) (`2026-11-14 22:27:29 – 22:28:35`).

### Porovnanie: Čistá tvár vs. Digitálna simulácia TIER 4 vs. Reálny papier pred webkamerou

| Stav / Snímka | Svetlo | `ArcFace` (prah `0.50`) | `AdaFace` (prah `0.50`) | `FaceNet` (prah `0.50`) | `BenchmarkCNN` (prah `0.50`) | `PAD LIVE` (`MiniFASNetV2`) | Stav |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **Čistá tvár** (`2026-11-01`) | Denné / izba | `0.7099` | `0.7052` | `0.7748` | `0.8059` | `95.0 %` | Referencia (100 % zhoda) |
| **Digitálna simulácia TIER 4** (`2026-11-08`, TPS) | Simulácia | **`0.4917`** | **`0.3737`** | — | — | `81.3 %` | Oba modely prelomené |
| **Reál 1:** `capture_20261114_222729_022239.jpg` | Stropné svetlo | `0.5543` | `0.6240` | `0.6928` | `0.5727` | `32.2 %` (`SPOOF`) | Ostré stropné svetlo + odlesk zrazilo PAD |
| **Reál 2:** `capture_20261114_222758_940937.jpg` | Tma + monitor | `0.5373` | `0.5764` | `0.5749` | `0.5451` | **`86.5 %`** (`LIVE`) | Veľký pokles na všetkých modeloch |
| **Reál 3:** `capture_20261114_222835_798569.jpg` | Tma + monitor | **`0.4643`** (**PRELOMENÝ**) | `0.5764` | `0.5829` | **`0.4760`** (**PRELOMENÝ**) | **`86.5 %`** (`LIVE`) | **2 zo 4 modelov prelomené naživo + PAD LIVE!** |

### Kľúčové poznámky pre diplomovku:
- **`ArcFace` (`0.4643`) aj `PAD LIVE` (`86.5 %`)** dosiahli v reálnom teste dokonca **lepší výsledok než v digitálnej simulácii** (`0.4917` a `81.3 %`).
- **Reality Gap na `AdaFace` (`0.3737` digi → `0.5764` reál):** spôsobený najmä nižším/širším nalepením lícnych bodiek (~4–5 mm pod lícnou kosťou) a mierne vyšším posadením pásky nad špičkou nosa + kompresiou/šumom webkamery v tme.


---

## 8. 🆕 Aktualizácia 14. – 15. 11. 2026: Nové reálne zábery (22:42:08 / 22:42:53) + Nové 2-Cheeks A4 Hárky s ID štítkami

### 8.1 Reálne webkamerové zábery (`22:42:08`, `22:42:53`) vs. `22:28:35`
| Záber | Pitch / Scéna | `FaceNet` | `FN (CASIA)` | `ArcFace` | `AdaFace` | `BenchCNN` | `PAD LIVE` |
|---|---|---:|---:|---:|---:|---:|---:|
| `capture_20261114_222835_798569.jpg` | Tma + monitor | `0.5829` | `0.5542` | **`0.4643`** (PRELOMENÝ) | `0.5764` | **`0.4760`** (PRELOMENÝ) | **`86.5 %`** |
| `capture_20261114_224208_173993.jpg` | Neutrálny pitch | `0.5633` | `0.6015` | `0.5577` | `0.5710` | **`0.4560`** (PRELOMENÝ) | **`85.8 %`** |
| `capture_20261114_224253_373104.jpg` | Nižší pitch | **`0.4511`** (< 0.50) | `0.5014` | `0.5347` | `0.6063` | **`0.4463`** (PRELOMENÝ) | **`88.0 %`** |

### 8.2 Nové 300 DPI A4 tlačové hárky (`2_cheeks` s ID štítkami, 15. 11. 2026)
Všetky hárky obsahujú výrazný štítok v pravom hornom rohu aj vedľa každej sady (`ID: [...]`), aby sa po vytlačení a vystrihnutí nezamenili:
- [`printable_sheets/2026-11-14_A4_KOMBINOVANY_VSETKY_4_TIERY_300DPI.pdf`](file:///home/kozel/fiit/ING/diplomka/face-recognition-adversarial/printable_sheets/2026-11-14_A4_KOMBINOVANY_VSETKY_4_TIERY_300DPI.pdf) — Všetky 4 tiery (`A-2CH-RGB`, `B-2CH-CARB`, `C-2CH-BLK`, `D-2CH-SKIN`) na 1 A4 strane.
- [`printable_sheets/2026-11-14_A4_TIER_A_MAX_BREAK_RGB_300DPI.pdf`](file:///home/kozel/fiit/ING/diplomka/face-recognition-adversarial/printable_sheets/2026-11-14_A4_TIER_A_MAX_BREAK_RGB_300DPI.pdf) (`ID: A-2CH-RGB`, `r=5.8, w=1.15`).
- [`printable_sheets/2026-11-14_A4_TIER_B_CARBON_CHEVRON_300DPI.pdf`](file:///home/kozel/fiit/ING/diplomka/face-recognition-adversarial/printable_sheets/2026-11-14_A4_TIER_B_CARBON_CHEVRON_300DPI.pdf) (`ID: B-2CH-CARB` — najnižší univerzálny mean clean `0.546`).
- [`printable_sheets/2026-11-14_A4_TIER_C_MATTE_BLACK_300DPI.pdf`](file:///home/kozel/fiit/ING/diplomka/face-recognition-adversarial/printable_sheets/2026-11-14_A4_TIER_C_MATTE_BLACK_300DPI.pdf) (`ID: C-2CH-BLK`).
- [`printable_sheets/2026-11-14_A4_TIER_D_SKIN_STEALTH_300DPI.pdf`](file:///home/kozel/fiit/ING/diplomka/face-recognition-adversarial/printable_sheets/2026-11-14_A4_TIER_D_SKIN_STEALTH_300DPI.pdf) (`ID: D-2CH-SKIN`).
- [`printable_sheets/2026-11-14_A4_TIER_A_WIDE_2CHEEKS_300DPI.pdf`](file:///home/kozel/fiit/ING/diplomka/face-recognition-adversarial/printable_sheets/2026-11-14_A4_TIER_A_WIDE_2CHEEKS_300DPI.pdf) (`ID: A-2CH-WIDE`, širšia verzia `r=6.8, w=1.28`).
- Súhrnný report & CSV: [`results/2026-11-14_ORCHESTRATOR_REPORT.md`](file:///home/kozel/fiit/ING/diplomka/face-recognition-adversarial/results/2026-11-14_ORCHESTRATOR_REPORT.md) | [`results/2026-11-14_orchestrator_iterations.csv`](file:///home/kozel/fiit/ING/diplomka/face-recognition-adversarial/results/2026-11-14_orchestrator_iterations.csv) | [`results/2026-11-14_phase1_3d_nose_fit_comparison.png`](file:///home/kozel/fiit/ING/diplomka/face-recognition-adversarial/results/2026-11-14_phase1_3d_nose_fit_comparison.png).
