# TokenForge Lab

**George Alfred Nyamema (GAN-007)** · Original CPU-scale language-model engineering experiment

A deliberately small causal transformer, implemented directly in NumPy with explicit forward and backward propagation, trained from scratch on a synthetic byte-sequence grammar. It demonstrates what changes when the model is adapted using a low-rank output projection and when its weights are stored in int8. No pretrained language model, API, employer data, external corpus or paid service is involved.

[Model card](MODEL_CARD.md) · [Measured results](artifacts/metrics.json) · [Loss curves](artifacts/loss_curve.png) · [Reproduction evidence](artifacts/reproducibility.json) · [Checkpoints](artifacts/)

## Run it locally

Python 3.10+ with NumPy and Matplotlib. The reference execution used Python 3.12.16 / NumPy 2.3.5; exact hash reproducibility was demonstrated on that same environment. Other platforms may differ in floating-point accumulation or compression while preserving the research logic.

```bash
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
python -m tokenforge.verify --out artifacts
python -m tokenforge.train demo --model base
python -m tokenforge.train demo --model lora
python -m tokenforge.train demo --model int8

# Train from scratch in a separate folder so published checkpoints remain unchanged.
python -m tokenforge.train train --out reproduced
python -m tokenforge.verify --out reproduced
```

Default prompt: `id=0700;kind=B;tag=`. The trained base generates `y`, the adapted model generates `r`, and the int8-storage variant also generates `r`. These are synthetic labels, not general-purpose language abilities.

## Architecture and dataset

- Fixed 259-token UTF-8 byte vocabulary: 256 bytes plus BOS, EOS and PAD. No vocabulary fitting on held-out data.
- One 32-wide pre-normalized causal self-attention block (single head, learned position embeddings), 64-wide tanh feed-forward block, layer normalization, output projection.
- 26,339 FP32 trainable base parameters, optimized with Adam and global gradient clipping. Explicit analytic gradients verified against finite-difference checks.
- 704 deterministic, unique, synthetic records, e.g. `id=0001;kind=A;tag=x`. Categories derive from a hashed record ID. No real people, businesses, financial or personal data.
- Base dataset: 384 train / 64 dev / 64 test; adaptation: 128 train / 32 dev / 32 test. Record IDs and strings disjoint; same simple grammar across splits.
- Base labels: A→x, B→y, C→z. Adaptation labels: A→q, B→r, C→s. This deliberate mapping change tests a narrow domain shift.
- Base training 500 steps, batch 16, Adam learning rate 0.003. LoRA adapter rank 4, alpha 8, 180 steps, learning rate 0.025, label-loss weight 8. Only output projection LoRA matrices train; all base weights frozen. LoRA parameters 1,164 (4.42% of base parameters).

## Held-out results

Each test set was scored after fitting; label accuracy is teacher-forced next-byte argmax at the tag position, NLL averages all target bytes; perplexity = exp(NLL).

| Model / test | Records | NLL | Perplexity | Token accuracy | Label accuracy |
|---|---:|---:|---:|---:|---:|
| Base / base | 64 | 0.59638 | 1.81554 | 84.52% | 64/64 |
| Base / adapt | 32 | 1.19867 | 3.31571 | 78.27% | 0/32 |
| LoRA / adapt | 32 | 0.38322 | 1.46701 | 84.52% | 32/32 |
| LoRA / base | 64 | 2.88747 | 17.94785 | 80.11% | 0/64 |
| Int8 / adapt | 32 | 0.38308 | 1.46679 | 84.52% | 32/32 |
| Int8 / base | 64 | 2.87466 | 17.71933 | 80.11% | 0/64 |

![Measured training and development losses](artifacts/loss_curve.png)

The LoRA changes the label mapping as designed, at the cost of forgetting the original mapping. This is substantial negative transfer — not a general model improvement. The training objective during adaptation gives the label position weight 8; development and held-out metrics are **unweighted**. Logged training values after step 0 are last minibatch objectives, so training and development curves are not directly comparable in adaptation.

## Quantization and reproducibility

Weight-only per-column symmetric int8 quantization of all two-dimensional matrices; float32 vector parameters and per-column scaling factors are retained. For inference the weights are dequantized once and run using FP32 NumPy kernels, **not** integer hardware acceleration. Actual raw bytes including scales: 105,356 → 30,168 (71.37% reduction). The adapter is 4,656 raw bytes by itself. Checkpoint archive sizes and timings are in metrics.json; timings depend on the hardware and are not evidence of quantized speedup.

Two independent default runs reproduced all four checkpoint SHA-256 hashes, loss-curve CSV, data manifest and held-out metrics exactly.

| Checkpoint | SHA-256 |
|---|---|
| base.npz | `4fb41dd60f2ae938af5e2ea5f9e14121d4d346c8e261b191f2f917a77bcb0f0a` |
| lora.npz | `d47041dbcd80786006080d80e2e9b9cbe9d54f6e290597cd3c20abfed87143c6` |
| merged.npz | `461ccb0a6966a412080b47753bff1d1e86ea7f8d3eda495201756081defa088a` |
| int8.npz | `53f8f8184973c594efe1456e99bf7e7deb1087b791d7f3403d83e0fadc8e7b3d` |

The project includes source, generated data manifests, exact checkpoint bytes, metrics, loss plot and reproduction verification. No public repository availability is assumed by this archive; it remains locally reproducible.

## Scope and limitations

This is an educational engineering experiment, not a pretrained model, production foundation model, language benchmark, financial prediction or deployment service. The tiny synthetic grammar is intentionally simple and contains no real natural-language task. Label accuracy is measured on a narrow remapped task and not representative of open-domain generation, external datasets or independent model quality. No safety tuning, multilingual benchmarks or production load tests were attempted. No external datasets, third-party weights, private data, or copied model implementations are incorporated. The implementations and synthetic fixtures were prepared with AI-assisted engineering; the measured results come from actual executable runs.
