# Odolnosť voči Adversariálnemu trénovaniu (`BenchmarkCNN-AT`) a PAD (Téza D)

## 1. Tréning a Robustness-Accuracy Trade-off (LFW 500 same + 500 diff)
- **CASIA tréningový beh (`Embedding-TRADES-PGD5`, $\epsilon=8.0/255$, 3 epochy, 9600 fotiek):** Val Clean Acc `95.00% -> 77.40%` | PGD-5 EmbCos `-0.6836 -> 0.6220` | PGD-5 ASR@0.5 `100.0% -> 12.5%`.

| Model | LFW ROC AUC | LFW Best Acc | Best Threshold | Same Mean | Diff Mean |
|---|---:|---:|---:|---:|---:|
| `BenchmarkCNN_Standard` | 0.9751 | 95.50% | 0.395 | 0.6833 | 0.0617 |
| `BenchmarkCNN_PGD_AT` | 0.9709 | 93.40% | 0.470 | 0.6630 | 0.1152 |

## 2. Digitálne White-Box a Fyzické/Hybridné útoky vs. PGD-AT + PAD
| Sekcia | Útok | Std Sim (ASR@0.5) | PGD-AT Sim (ASR@0.5) | ArcFace | AdaFace | PAD Live |
|---|---|---|---|---:|---:|---:|
| Digital_WB | `FGSM_8_255` (->BenchmarkCNN_Standard) | 0.5409 (30.0%) | **0.9215 (0.0%)** | - | - | **56.4%** |
| Digital_WB | `PGD20_8_255` (->BenchmarkCNN_Standard) | -0.9450 (100.0%) | **0.9549 (0.0%)** | - | - | **85.1%** |
| Digital_WB | `FGSM_8_255` (->BenchmarkCNN_PGD_AT) | 0.5586 (25.0%) | **0.7846 (0.0%)** | - | - | **76.0%** |
| Digital_WB | `PGD20_8_255` (->BenchmarkCNN_PGD_AT) | -0.0921 (100.0%) | **0.3062 (85.0%)** | - | - | **83.6%** |
| Physical_Hybrid_TEST6 | `Clean_Face` (->All_Defenses) | 0.7622 (0.0%) | **0.7877 (0.0%)** | 0.677 | 0.7049 | **61.5%** |
| Physical_Hybrid_TEST6 | `SinglePatch_ArcFace_BB` (->All_Defenses) | 0.4993 (50.0%) | **0.6607 (0.0%)** | 0.6032 | 0.6034 | **46.1%** |
| Physical_Hybrid_TEST6 | `BioMesh_v3_2ch_BlackBox_AT` (->All_Defenses) | 0.3988 (100.0%) | **0.5891 (33.3%)** | 0.5734 | 0.4459 | **27.9%** |
| Physical_Hybrid_TEST6 | `BioMesh_v3_3ch_BlackBox_AT` (->All_Defenses) | 0.3826 (100.0%) | **0.5943 (33.3%)** | 0.5213 | 0.4327 | **22.7%** |
| Physical_Hybrid_TEST6 | `BioMesh_v3_EyeBlack_BlackBox_AT` (->All_Defenses) | 0.4294 (83.3%) | **0.6125 (0.0%)** | 0.5108 | 0.4046 | **37.5%** |
| Physical_Hybrid_TEST6 | `BioMesh_v3_EB3ch_BlackBox_AT` (->All_Defenses) | 0.4000 (100.0%) | **0.5905 (16.7%)** | 0.4525 | 0.3839 | **33.1%** |
| Physical_Hybrid_TEST6 | `BioMesh_v3_Adaptive_AT_PAD` (->All_Defenses) | 0.3578 (100.0%) | **0.4988 (33.3%)** | 0.5356 | 0.4997 | **29.6%** |

- Čas vyhodnotenia: `352.6s`
