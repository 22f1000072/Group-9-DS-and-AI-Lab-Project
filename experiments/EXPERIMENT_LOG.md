# Experiment Log

One row per training run. Dev WER = the fixed LibriSpeech dev set (2,000 utterances, clean and with seeded noise);
for the full runs the best checkpoint (`best/`), for the sweep the value after 8,000 steps. Test WER = test-clean /
test-other with the 4-gram LM. Hardware: 1 × NVIDIA L40S. Per-step logs: `experiments/runs/<run>/train_log.csv`,
`eval_log.csv`; resolved settings: `experiments/runs/<run>/config.json`; weights: Hugging Face (links in the README).

| Run ID | Date | Config | Seed | Data | Steps (best) | Dev WER clean / noisy / mean | Test WER (LM) | Artifact | Notes |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| A_clean | 17/11/2026 | `configs/train_A_clean.yaml` | 42 | train-clean-100 | 36k (34k) | 9.29 / 34.87 / 22.08 % | 3.69 / 9.04 % | [HF](https://huggingface.co/kumargulshan/wav2vec2-base-ls100-clean) | clean baseline (Model A) |
| B_noisy | 17/11/2026 | `configs/train_B_noisy.yaml` | 42 | train-clean-100 + noise | 36k (34k) | 9.26 / 17.37 / 13.32 % | 3.70 / 8.85 % | [HF](https://huggingface.co/kumargulshan/wav2vec2-base-ls100-noise-aug) | noise-aware training (Model B), lr 5e-5 |
| hp_base | 17–18/11/2026 | B recipe | 42 | as B | 8k | 12.29 / 21.98 / 17.13 % | — | `experiments/runs/hp_base/` | sweep reference |
| hp_lr1e-4 | 17–18/11/2026 | `--set lr=1e-4` | 42 | as B | 8k | 10.83 / 19.95 / 15.39 % | — | `experiments/runs/hp_lr1e-4/` | faster convergence |
| hp_lr2e-5 | 17–18/11/2026 | `--set lr=2e-5` | 42 | as B | 8k | 19.09 / 29.43 / 24.26 % | — | `experiments/runs/hp_lr2e-5/` | too slow |
| hp_mask_light | 17–18/11/2026 | light masking, LayerDrop 0.05 | 42 | as B | 8k | 10.13 / 19.51 / 14.82 % | — | `experiments/runs/hp_mask_light/` | best at 8k but overfits |
| hp_bs320 | 17–18/11/2026 | 320 s batches | 42 | as B | 8k | 13.69 / 23.70 / 18.70 % | — | `experiments/runs/hp_bs320/` | half the audio per step |
| hp_pclean0.5 | 17–18/11/2026 | 50 % clean | 42 | as B | 8k | 11.90 / 22.35 / 17.12 % | — | `experiments/runs/hp_pclean0.5/` | no change |
| hp_snr-5 | 17–18/11/2026 | SNR −5–20 dB | 42 | as B | 8k | 12.75 / 22.01 / 17.38 % | — | `experiments/runs/hp_snr-5/` | no gain |
| B2_lr1e-4 | 18/11/2026 | `configs/train_B2_lr1e-4.yaml` | 42 | as B | 36k (36k) | 9.08 / 17.03 / 13.06 % | 3.67 / 9.18 % | [HF](https://huggingface.co/kumargulshan/wav2vec2-base-ls100-noise-aug-lr1e-4) | sweep winner at full length |
| B460 | 18/11/2026 | `configs/train_B460.yaml` | 42 | train-clean-100 + 360 (464 h) + noise | 80k (80k) | 7.52 / 13.90 / 10.71 % | 2.97 / 7.58 % | [HF](https://huggingface.co/kumargulshan/wav2vec2-base-ls460-noise-aug) | lr 1e-4 |
| **B960_rev** | 19/11/2026 | `configs/train_B960_rev.yaml` | 42 | all 960 h + noise, reverb, speed, telephone | 40k (38k) | 6.81 / 12.93 / 9.87 % | 2.97 / 7.01 % | [HF](https://huggingface.co/kumargulshan/wav2vec2-base-ls960-noise-robust) | from B460; **model used by the app** |
| B960_rev_s2 | 19/11/2026 | `configs/train_B960_rev_s2.yaml` | 7 | as B960_rev | 40k (40k) | 6.87 / 13.03 / 9.95 % | 2.97 / 7.06 % | [HF](https://huggingface.co/kumargulshan/wav2vec2-base-ls960-noise-robust-seed7) | second seed, ROVER member |
| rover3_final | 19/11/2026 | `scripts/rover.py` λ 0.5 | — | B960_rev_s2 + B960_rev + B460 | — | — | 2.89 / 6.92 % | `experiments/results/rover3_final/` | final evaluated system |

Details and discussion: [Milestone 4 report](../milestones/M4_training/Milestone4_Group9_Training_Report.md), §2 and §5.
