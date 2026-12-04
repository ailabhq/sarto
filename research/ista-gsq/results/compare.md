
### qwen

| File | GB (trunk GB) | Mean KLD | p99 KLD | Top-1 | 8K slice KLD / top-1 | Band | 8K tok/s | Responsive | Tokenizer check |
|---|---|---|---|---|---|---|---|---|---|
| `Qwen3.8-27B-GSQ-RCO-IQ2_XS.gguf` | 8.42 | 0.1681 | 1.674 | 86.3% | 0.0329 / 95.3% | Rejected | 7.75 | yes | pass |
| `Qwen3.8-27B-GSQ-RCO-IQ2_S.gguf` | 9.26 | 0.1102 | 1.107 | 88.9% | 0.0243 / 97.1% | Rejected | 7.56 | yes | pass |
| `Qwen3.8-27B-GSQ-RCO-IQ3_XXS.gguf` | 10.09 | 0.0715 | 0.730 | 91.2% | 0.0135 / 97.9% | Lossy | 7.33 | yes | pass |
| `Qwen3.8-27B-UD-IQ3_XXS.gguf` | 10.93 (10.58) | 0.0597 | 0.529 | 91.8% | 0.0185 / 97.7% | Lossy | 7.04 | yes | pass |
| `Qwen3.8-27B-GSQ-RCO-IQ3_S.gguf` | 11.77 | 0.0331 | 0.332 | 94.2% | 0.0074 / 97.9% | Lossy | 4.55 | yes | pass |

### ink

| File | GB (trunk GB) | Mean KLD | p99 KLD | Top-1 | 8K slice KLD / top-1 | Band | 8K tok/s | Responsive | Tokenizer check |
|---|---|---|---|---|---|---|---|---|---|
| `Inkling-2-Mini-GSQ-RCO-IQ2_S.gguf` | 8.98 | 0.0868 | 0.919 | 90.5% | 0.0102 / 98.0% | Lossy | 19.24 | yes | pass |
| `Inkling-2-Mini-UD-Q2_K_XL.gguf` | 9.14 | 0.0490 | 0.495 | 92.7% | 0.0094 / 98.4% | Lossy | - | - | pass |
| `Inkling-2-Mini-GSQ-RCO-Q2_K_XL.gguf` | 9.79 | 0.0556 | 0.621 | 92.3% | 0.0083 / 97.7% | Lossy | 18.35 | yes | pass |
| `Inkling-2-Mini-GSQ-RCO-IQ3_XXS.gguf` | 10.61 | 0.0388 | 0.413 | 93.9% | 0.0058 / 98.6% | Lossy | 18.07 | yes | pass |
| `Inkling-2-Mini-GSQ-RCO-IQ3_S.gguf` | 11.43 | 0.0274 | 0.291 | 94.9% | 0.0042 / 98.6% | Lossy | 16.33 | yes | pass |
| `Inkling-2-Mini-UD-IQ3_XXS.gguf` | 11.66 | 0.0204 | 0.200 | 95.4% | 0.0040 / 99.6% | Lossy | 14.43 | yes | pass |
