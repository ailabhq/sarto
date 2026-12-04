| Role | qwen-gsq-iq2xs | qwen-gsq-iq2s | qwen-gsq-iq3xxs | qwen-gsq-iq3s | qwen-ud-iq3xxs |
|---|---|---|---|---|---|
| `ffn_down.weight` | 1.690 GiB / 2.54 | 1.870 GiB / 2.82 | 2.041 GiB / 3.07 | 2.419 GiB / 3.64 | 2.073 GiB / 3.12 |
| `ffn_up.weight` | 1.619 GiB / 2.44 | 1.736 GiB / 2.61 | 1.911 GiB / 2.88 | 2.244 GiB / 3.38 | 2.013 GiB / 3.03 |
| `ffn_gate.weight` | 1.519 GiB / 2.29 | 1.622 GiB / 2.44 | 1.816 GiB / 2.73 | 2.226 GiB / 3.35 | 1.926 GiB / 2.90 |
| `attn_qkv.weight` | 0.676 GiB / 2.31 | 0.780 GiB / 2.66 | 0.856 GiB / 2.92 | 1.008 GiB / 3.44 | 0.904 GiB / 3.09 |
| `ssm_out.weight` | 0.495 GiB / 2.82 | 0.551 GiB / 3.14 | 0.612 GiB / 3.48 | 0.670 GiB / 3.81 | 0.631 GiB / 3.59 |
| `output.weight` | 0.629 GiB / 4.25 | 0.629 GiB / 4.25 | 0.629 GiB / 4.25 | 0.666 GiB / 4.50 | 0.666 GiB / 4.50 |
| `attn_gate.weight` | 0.391 GiB / 2.22 | 0.442 GiB / 2.51 | 0.503 GiB / 2.86 | 0.621 GiB / 3.53 | 0.540 GiB / 3.07 |
| `token_embd.weight` | 0.259 GiB / 1.75 | 0.379 GiB / 2.56 | 0.379 GiB / 2.56 | 0.379 GiB / 2.56 | 0.389 GiB / 2.62 |
| `attn_q.weight` | 0.275 GiB / 2.34 | 0.303 GiB / 2.59 | 0.341 GiB / 2.91 | 0.368 GiB / 3.14 | 0.358 GiB / 3.06 |
| `mtp` | - | - | - | - | 0.327 GiB / 6.61 |
| `attn_output.weight` | 0.165 GiB / 2.81 | 0.181 GiB / 3.08 | 0.176 GiB / 3.00 | 0.218 GiB / 3.71 | 0.225 GiB / 3.84 |
| `attn_v.weight` | 0.032 GiB / 3.30 | 0.034 GiB / 3.48 | 0.036 GiB / 3.71 | 0.039 GiB / 4.00 | 0.048 GiB / 4.94 |
| `attn_k.weight` | 0.031 GiB / 3.17 | 0.032 GiB / 3.25 | 0.036 GiB / 3.69 | 0.040 GiB / 4.10 | 0.041 GiB / 4.15 |
| `ssm_alpha.weight` | 0.022 GiB / 16.00 | 0.022 GiB / 16.00 | 0.022 GiB / 16.00 | 0.022 GiB / 16.00 | 0.012 GiB / 8.50 |
| `ssm_beta.weight` | 0.022 GiB / 16.00 | 0.022 GiB / 16.00 | 0.022 GiB / 16.00 | 0.022 GiB / 16.00 | 0.012 GiB / 8.50 |
| file bytes | 8,422,841,472 | 9,259,510,912 | 10,094,357,632 | 11,771,546,784 | 10,934,860,704 |

| Role @ eighth of depth (bpw) | qwen-gsq-iq2xs | qwen-gsq-iq2s | qwen-gsq-iq3xxs | qwen-gsq-iq3s | qwen-ud-iq3xxs |
|---|---|---|---|---|---|
| `attn_gate.weight@0` | 2.10 | 2.36 | 3.08 | 3.45 | 3.39 |
| `attn_gate.weight@1` | 2.01 | 2.01 | 2.33 | 2.83 | 2.65 |
| `attn_gate.weight@2` | 1.99 | 2.39 | 2.70 | 3.68 | 2.84 |
| `attn_gate.weight@3` | 2.00 | 2.36 | 2.62 | 3.51 | 3.38 |
| `attn_gate.weight@4` | 2.47 | 2.61 | 2.98 | 3.55 | 3.06 |
| `attn_gate.weight@5` | 2.56 | 2.80 | 3.12 | 3.39 | 2.98 |
| `attn_gate.weight@6` | 2.39 | 2.74 | 3.07 | 3.88 | 2.91 |
| `attn_gate.weight@7` | 2.27 | 2.82 | 2.98 | 3.98 | 3.38 |
| `attn_output.weight@0` | 1.66 | 2.81 | 2.19 | 3.25 | 3.78 |
| `attn_output.weight@1` | 2.03 | 2.03 | 2.19 | 3.44 | 2.56 |
| `attn_output.weight@2` | 1.81 | 3.00 | 2.44 | 3.44 | 3.44 |
| `attn_output.weight@3` | 3.44 | 3.25 | 3.44 | 3.44 | 4.25 |
| `attn_output.weight@4` | 3.25 | 3.25 | 3.44 | 4.38 | 4.25 |
| `attn_output.weight@5` | 3.44 | 3.44 | 3.44 | 3.84 | 3.97 |
| `attn_output.weight@6` | 3.44 | 3.44 | 3.44 | 4.50 | 4.25 |
| `attn_output.weight@7` | 3.44 | 3.44 | 3.44 | 3.44 | 4.25 |
| `attn_q.weight@0` | 2.34 | 2.34 | 2.62 | 2.34 | 2.62 |
| `attn_q.weight@1` | 2.34 | 2.62 | 2.62 | 2.62 | 2.62 |
| `attn_q.weight@2` | 2.34 | 2.34 | 2.34 | 3.03 | 2.75 |
| `attn_q.weight@3` | 2.62 | 2.62 | 3.06 | 3.44 | 3.25 |
| `attn_q.weight@4` | 2.34 | 2.34 | 2.84 | 3.44 | 3.06 |
| `attn_q.weight@5` | 2.34 | 2.56 | 3.06 | 3.66 | 3.25 |
| `attn_q.weight@6` | 2.06 | 2.44 | 3.06 | 3.06 | 3.25 |
| `attn_q.weight@7` | 2.34 | 3.44 | 3.66 | 3.56 | 3.66 |
| `attn_qkv.weight@0` | 2.19 | 2.50 | 2.80 | 3.51 | 3.09 |
| `attn_qkv.weight@1` | 1.91 | 2.14 | 2.46 | 3.06 | 2.32 |
| `attn_qkv.weight@2` | 2.38 | 2.58 | 2.76 | 3.11 | 3.11 |
| `attn_qkv.weight@3` | 2.19 | 2.54 | 2.79 | 3.31 | 3.25 |
| `attn_qkv.weight@4` | 2.40 | 2.81 | 3.50 | 3.84 | 3.17 |
| `attn_qkv.weight@5` | 2.27 | 2.56 | 2.75 | 3.58 | 3.19 |
| `attn_qkv.weight@6` | 2.71 | 3.26 | 3.00 | 3.82 | 3.19 |
| `attn_qkv.weight@7` | 2.42 | 2.91 | 3.32 | 3.28 | 3.38 |
| `ffn_down.weight@0` | 2.35 | 2.62 | 2.62 | 3.27 | 2.77 |
| `ffn_down.weight@1` | 1.84 | 2.50 | 2.45 | 2.80 | 1.98 |
| `ffn_down.weight@2` | 2.31 | 2.59 | 2.89 | 3.25 | 2.86 |
| `ffn_down.weight@3` | 2.28 | 2.42 | 2.97 | 3.62 | 3.14 |
| `ffn_down.weight@4` | 2.55 | 2.96 | 3.12 | 3.90 | 3.28 |
| `ffn_down.weight@5` | 2.51 | 2.72 | 3.34 | 3.88 | 3.16 |
| `ffn_down.weight@6` | 3.16 | 3.23 | 3.62 | 4.24 | 3.59 |
| `ffn_down.weight@7` | 3.35 | 3.48 | 3.59 | 4.18 | 4.18 |
| `ffn_gate.weight@0` | 1.91 | 2.19 | 2.31 | 2.91 | 2.38 |
| `ffn_gate.weight@1` | 2.05 | 1.98 | 2.47 | 2.55 | 2.12 |
| `ffn_gate.weight@2` | 1.95 | 2.12 | 2.19 | 2.95 | 2.53 |
| `ffn_gate.weight@3` | 1.98 | 2.28 | 2.91 | 3.10 | 3.00 |
| `ffn_gate.weight@4` | 2.09 | 2.38 | 2.73 | 3.48 | 2.88 |
| `ffn_gate.weight@5` | 2.63 | 2.52 | 2.76 | 3.77 | 3.05 |
| `ffn_gate.weight@6` | 2.59 | 2.79 | 2.98 | 3.90 | 3.11 |
| `ffn_gate.weight@7` | 3.10 | 3.28 | 3.52 | 4.15 | 4.15 |
| `ffn_up.weight@0` | 1.99 | 2.21 | 2.34 | 2.84 | 2.41 |
| `ffn_up.weight@1` | 1.87 | 2.05 | 2.22 | 2.89 | 1.94 |
| `ffn_up.weight@2` | 2.44 | 2.22 | 2.41 | 3.14 | 2.73 |
| `ffn_up.weight@3` | 2.56 | 2.73 | 2.77 | 3.50 | 3.14 |
| `ffn_up.weight@4` | 2.38 | 2.60 | 3.09 | 3.57 | 3.16 |
| `ffn_up.weight@5` | 2.31 | 2.70 | 3.09 | 3.75 | 3.25 |
| `ffn_up.weight@6` | 2.73 | 2.92 | 3.35 | 3.44 | 3.34 |
| `ffn_up.weight@7` | 3.23 | 3.48 | 3.76 | 3.91 | 4.28 |
| `ssm_out.weight@0` | 3.05 | 3.45 | 3.71 | 4.02 | 4.06 |
| `ssm_out.weight@1` | 2.48 | 2.52 | 2.96 | 3.31 | 3.25 |
| `ssm_out.weight@2` | 2.75 | 2.96 | 3.51 | 3.38 | 3.23 |
| `ssm_out.weight@3` | 2.49 | 3.04 | 3.45 | 3.84 | 3.45 |
| `ssm_out.weight@4` | 2.72 | 3.08 | 3.25 | 3.78 | 3.38 |
| `ssm_out.weight@5` | 2.71 | 3.11 | 3.57 | 3.89 | 3.38 |
| `ssm_out.weight@6` | 3.10 | 3.55 | 3.82 | 4.33 | 3.84 |
| `ssm_out.weight@7` | 3.23 | 3.38 | 3.60 | 3.93 | 4.11 |

| | qwen-gsq-iq2xs | qwen-gsq-iq2s | qwen-gsq-iq3xxs | qwen-gsq-iq3s | qwen-ud-iq3xxs |
|---|---|---|---|---|---|
| Spearman(group bpw, measured KLD per weight) | 0.77 | 0.76 | 0.78 | 0.79 | 0.91 |
| Same, within a role across depth (mean over roles) | 0.51 | 0.61 | 0.61 | 0.78 | 0.62 |
