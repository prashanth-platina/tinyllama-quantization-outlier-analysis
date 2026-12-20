# Quantization Outlier Analysis on TinyLlama

Why do a tiny fraction of activation channels make INT8 quantization so much harder — and what happens if we keep only those channels in FP16?

This notebook explores the outlier-dimension problem hands-on with **TinyLlama-1.1B-Chat-v1.0**.

## What I did

- Loaded TinyLlama (1.10B parameters, 22 layers, hidden dimension 2048)
- Collected activations from all 44 attention-output and MLP down-projection layers using forward hooks, over 13 calibration prompts (conversation, code, maths, multilingual text, technical jargon and edge cases)
- Analysed the first attention output layer in detail (184 tokens)
- Detected outlier channels at the 99.5th percentile
- Simulated naive uniform INT8 quantization vs. mixed-precision quantization (normal channels in INT8, outlier channels kept in FP16)
- Measured MSE, MAE, SNR and memory per token

## Key results (layer 0, attention output)

| Metric | Result |
|---|---|
| Outlier channels | **11 of 2048 (0.54%)** |
| Outlier vs normal magnitude | **11.2x** (mean) |
| Naive INT8 precision use (normal channel) | 25 of 256 bins (9.8%) |
| MSE improvement, mixed vs naive | **27.2x lower** |
| MAE improvement | 5.2x lower |
| SNR | 20.99 dB (naive) -> **35.34 dB** (mixed), +14.35 dB |
| Memory per token | 4,096 B (FP16) -> **2,059 B** (mixed) |
| Memory saving vs FP16 | **49.7%**, for only +0.5% overhead vs naive INT8 |

## Key insight

Keeping just **0.54% of channels in FP16** gives almost the full INT8 memory saving (49.7%) with **27.2x better MSE** than quantizing everything naively. The outliers are few, but they set the quantization scale for everyone else.

## Notebook

`quantization-outlier-analysis-tinyllama.ipynb` — run top to bottom in Colab or locally.

## Limitations

- Small calibration set (13 prompts, 184 tokens in the analysed layer)
- Detailed analysis focuses on one layer; other layers may behave differently
- Simulated quantization on activations, not a full end-to-end quantized model evaluation (no perplexity / downstream task scores yet)

## Next steps

- Larger, standard calibration set (e.g. WikiText / C4 samples)
- Per-layer outlier analysis across all 44 collected layers
- Compare with SmoothQuant / AWQ-style approaches
- End-to-end perplexity evaluation

## Tech

Python, PyTorch, Hugging Face Transformers, NumPy, Matplotlib, Seaborn
