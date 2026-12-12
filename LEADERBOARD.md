# KhichdiBench leaderboard

| # | Model | Avg | comi-lingua/mt-en<br><sub>chrf++</sub> | comi-lingua/mt-romanized<br><sub>chrf++</sub> | tanglish-sts<br><sub>Spearman ×100</sub> | Roman script<br><sub>% of answers</sub> | Run on |
|---|---|---|---|---|---|---|---|
| 1 | `ibm-granite/granite-3.3-2b-instruct` | **45.1** | 55.5 | 3.3 | 76.5 | 0% | CPU fp32 |
| 2 | `Qwen/Qwen3-1.7B` | **41.4** | 56.5 | 11.6 | 56.3 | 0% | GPU fp16 |
| 3 | `HuggingFaceTB/SmolLM2-1.7B-Instruct` | **36.8** | 39.4 | 10.2 | 60.7 | 0% | GPU fp16 |
| 4 | `tiiuae/Falcon3-1B-Instruct` | **36.3** | 32.0 | 13.2 | 63.6 | 0% | CPU fp32 |
| 5 | `Qwen/Qwen2.5-1.5B-Instruct` | **29.4** | 44.0 | 9.2 | 35.0 | 1% | GPU fp16 |
| 6 | `Qwen/Qwen2.5-0.5B-Instruct` | **21.1** | 30.6 | 13.5 | 19.2 | 14% | GPU fp16 |
| 7 | `Qwen/Qwen3-0.6B` | **18.5** | 41.6 | 13.9 | 0.0† | 15% | GPU fp16 |
| 8 | `sarvamai/sarvam-1` | **18.2** | 28.4 | 7.5 | 18.7 | 5% | CPU fp32 |
| 9 | `LiquidAI/LFM2-1.2B` | **12.3** | 31.1 | 1.8 | 4.0 | 1% | CPU fp32 |
| 10 | `allenai/OLMo-2-0425-1B-Instruct` | **11.9** | 39.6 | 7.0 | -11.0 | 0% | CPU fp32 |
| 11 | `HuggingFaceTB/SmolLM2-360M-Instruct` | **10.9** | 25.1 | 9.5 | -1.8 | 0% | CPU fp32 |

All scores are on a 0-100 scale (Spearman's rho is multiplied by 100). Avg covers the dataset-backed tasks only.

Roman script = share of romanized-Hindi answers written entirely in Roman script, which is what the task asks for. The rest contain Devanagari (or are empty).

† The model gave every item the same rating, so the correlation is undefined and reported as 0.

### Score by amount of code-mixing

CMI = Code-Mixing Index (0 = one language, higher = more mixed). Buckets: none [0, 0.01), light [0.01, 17), heavy [17, 100).

| Model | comi-lingua/mt-en · none | comi-lingua/mt-en · light | comi-lingua/mt-en · heavy | comi-lingua/mt-romanized · none | comi-lingua/mt-romanized · light | comi-lingua/mt-romanized · heavy |
|---|---|---|---|---|---|---|
| `ibm-granite/granite-3.3-2b-instruct` | 62.5 | 51.4 | 50.5 | 3.4 | 3.4 | 3.1 |
| `Qwen/Qwen3-1.7B` | 63.6 | 52.0 | 51.4 | 17.4 | 5.9 | 8.4 |
| `HuggingFaceTB/SmolLM2-1.7B-Instruct` | 43.2 | 34.9 | 38.2 | 17.2 | 5.0 | 5.0 |
| `tiiuae/Falcon3-1B-Instruct` | 34.9 | 27.1 | 32.1 | 17.8 | 8.8 | 10.5 |
| `Qwen/Qwen2.5-1.5B-Instruct` | 51.0 | 39.7 | 39.1 | 15.1 | 4.7 | 5.1 |
| `Qwen/Qwen2.5-0.5B-Instruct` | 33.2 | 27.5 | 29.7 | 18.8 | 8.9 | 10.3 |
| `Qwen/Qwen3-0.6B` | 45.7 | 39.1 | 38.6 | 17.8 | 10.3 | 11.6 |
| `sarvamai/sarvam-1` | 30.2 | 25.6 | 28.3 | 8.9 | 8.4 | 4.8 |
| `LiquidAI/LFM2-1.2B` | 34.2 | 26.6 | 30.6 | 1.1 | 2.6 | 2.0 |
| `allenai/OLMo-2-0425-1B-Instruct` | 45.4 | 32.7 | 37.9 | 10.1 | 4.0 | 5.2 |
| `HuggingFaceTB/SmolLM2-360M-Instruct` | 27.2 | 19.6 | 26.2 | 15.9 | 4.4 | 5.2 |

Cases per bucket: comi-lingua/mt-en · heavy = 109, comi-lingua/mt-en · light = 71, comi-lingua/mt-en · none = 120, comi-lingua/mt-romanized · heavy = 94, comi-lingua/mt-romanized · light = 79, comi-lingua/mt-romanized · none = 127.
