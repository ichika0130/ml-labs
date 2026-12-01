# Lab 8: Quantization and export

## 1. Goal

Quantize weights by hand at 8, 4 and 2 bits and measure the error, with per-tensor and per-channel scales. Then apply post-training dynamic and static quantization to the Lab 7 models, export them to ONNX and check that ONNX Runtime gives the same outputs, and compare all variants (baseline, pruned, distilled, each also quantized) by accuracy, size and latency. Finally, choose a variant for Cloud, Edge, Mobile and TinyML. The individual project baseline is committed separately (§3.6).

## 2. Method

**Environment.** Python 3.10.12, PyTorch 2.3.1, ONNX 1.16.1, ONNX Runtime 1.18.0 (all versions in `results/versions.txt`). As in Labs 5–7, everything ran in the Linux ARM virtual machine on the MacBook (4 vCPUs, CPU only). **Quantization backend: qnnpack** (the ARM backend, as for Apple Silicon), recorded in every result file. All results are reproduced with `bash lab08/src/run_all.sh`.

**Models.** The trained models from Lab 7 (`lab07/checkpoints`), same Fashion-MNIST split (55k / 5k / 10k), all accuracies on the 10,000 test images:

| Name here | Lab 7 model | Parameters | Lab 7 test acc |
|---|---|---|---|
| baseline | oversized CNN | 1,035,132 | 0.9231 |
| pruned_global90 | global magnitude pruning, 90% zeros, fine-tuned | 1,035,132 (103,859 non-zero) | 0.9281 |
| pruned_structured25 | 25% of filters removed, fine-tuned | 759,484 | 0.9295 |
| distilled | student trained with the teacher (seed 1) | 102,482 | 0.9082 |

**Task 1, manual quantization (`src/manual_quant.py`).** Symmetric, zero-point 0: qmax = 2^(bits−1) − 1 (127, 7, 1), scale = max|W| / qmax, q = clamp(round(W / scale), −qmax, qmax), W_hat = q · scale. Per tensor: one scale; per channel: one scale per output channel. Error: MSE and SQNR = 10 log10(mean W² / MSE). Main tensor: `conv2` of the baseline (64 × 32 × 3 × 3 = 18,432 weights); `fc1` (150 × 6272) for comparison. The hand-made int8 result was checked against `torch.quantize_per_tensor`. To see what the error means, the quantized-and-restored weights were also put back into the model (weights only, activations FP32) and the test accuracy measured.

**Task 2, dynamic quantization.** `torch.ao.quantization.quantize_dynamic` on `nn.Linear`. Weights are stored as int8; activations are quantized on the fly in every call. PyTorch supports only Linear/RNN layers here, so the convolutions stay FP32.

**Task 3, static quantization.** FX graph mode (`prepare_fx` / `convert_fx`) with the backend's default qconfig. FX mode is needed because the model applies ReLU and max-pool as functions, which eager mode cannot quantize. Defaults: activations use a HistogramObserver, which chooses the range with the smallest quantization error; weights are int8, symmetric, per tensor. Calibration: 500 random training images (seed 0), never validation or test images. A second experiment calibrates the baseline on different sets to see why the calibration data matters.

**Task 4, ONNX (`src/onnx_export.py`).** `torch.onnx.export`, opset 17, dynamic batch dimension, checked with `onnx.checker`. Validation on all 10,000 test images:
- the largest absolute difference between ONNX Runtime and PyTorch logits (requirement: < 1e-4);
- the difference of each from a float64 reference;
- the share of identical predicted classes.

Extra variant: ONNX Runtime's own dynamic 8-bit quantization of the exported file. It uses uint8 weights, because ORT has no CPU kernel for dynamically quantized convolutions with int8 weights (ConvInteger with int8 weights fails to load).

**Measurements.**
- **Size:** the `state_dict` saved with `torch.save` (ONNX: the `.onnx` file). Also the same file compressed with gzip.
- **Latency:** same protocol as Lab 7. Real test images; batch 1 and 128; 1 and 4 threads. All variants are timed in 5 interleaved rounds, and each round takes the median of 100 calls (batch 1) or 15 calls (batch 128) after warm-up. Reported: the median over the rounds; min and max are in the CSV files.
- **Profile:** `torch.profiler` was used for the FP32 and static int8 models, to explain the latency results (`results/static_quant_profile.csv`).

## 3. Results

### 3.1 Manual quantization (`results/manual_quant_error.csv`, `results/manual_quant_accuracy.csv`, `results/manual_quant.png`)

![manual quantization](results/manual_quant.png)

| Tensor | Bits | Granularity | MSE | SQNR (dB) | Levels used | Weights mapped to 0 |
|---|---|---|---|---|---|---|
| conv2 | 8 | per-tensor | 2.36e-6 | 34.9 | 145 of 255 | 2.5% |
| conv2 | 8 | per-channel | **4.78e-7** | **41.8** | 254 | 1.1% |
| conv2 | 4 | per-tensor | 7.83e-4 | 9.7 | 12 of 15 | 46.9% |
| conv2 | 4 | per-channel | **1.56e-4** | **16.7** | 15 | 20.7% |
| conv2 | 2 | per-tensor | 7.12e-3 | 0.1 | 3 | 99.8% |
| conv2 | 2 | per-channel | 4.92e-3 | 1.7 | 3 | 90.0% |
| fc1 | 8 | per-tensor | 1.70e-6 | 29.7 | 159 of 255 | 9.7% |
| fc1 | 8 | per-channel | **2.54e-7** | **38.0** | 255 | 1.6% |
| fc1 | 4 | per-tensor | 3.54e-4 | 6.5 | 12 of 15 | 78.9% |
| fc1 | 4 | per-channel | **8.22e-5** | **12.9** | 15 | 26.4% |
| fc1 | 2 | per-tensor | 1.59e-3 | 0.0 | 3 | 100.0% |
| fc1 | 2 | per-channel | 1.43e-3 | 0.5 | 3 | 87.0% |

The int8 per-tensor values are identical to `torch.quantize_per_tensor` with the same scale and zero-point 0 (0 of 18,432 and 0 of 940,800 values differ).

**Test accuracy with quantized weights** (activations FP32; FP32 model: 0.9231):

| Weights quantized | 8-bit per-tensor | 8-bit per-channel | 4-bit per-tensor | 4-bit per-channel | 2-bit per-tensor | 2-bit per-channel |
|---|---|---|---|---|---|---|
| conv2 only | 0.9231 | 0.9231 | 0.9210 | 0.9229 | 0.2031 | 0.7906 |
| all conv and linear layers | 0.9232 | 0.9232 | 0.9159 | 0.9193 | 0.1000 | 0.1964 |

- **Fewer bits:** going from 8 to 4 bits makes the step 18× larger (127 / 7) and the MSE about 330× larger (conv2 per-tensor). This is what rounding noise predicts: it grows with the square of the step, and 18² ≈ 330. 8 bits cost nothing in accuracy, 4 bits cost 0.4–0.7 pt, and 2 bits destroy the model.
- **2 bits:** symmetric 2-bit has only 3 levels (−s, 0, +s) with s = max|W|. Every weight smaller than max|W|/2 becomes 0, which is 99.8% of conv2 per tensor. The SQNR of 0.1 dB means the error is as large as the weights themselves.
- **Per-channel is always better,** with 4.3–6.7× lower MSE at 4 and 8 bits. Figure (b) shows why: in conv2, one channel has max|W| = 0.67, while most channels stay between about 0.2 and 0.35, and two are below 0.08. With one shared scale, that single channel sets the step for all 64 channels. Most channels then use only a small part of the grid, so only 145 of the 255 int8 levels are used. At 4 bits, 47% of conv2's weights collapse to 0 per tensor, but only 21% per channel. This is why per-channel scaling matters most at low bit widths: at 2 bits, conv2 alone is recoverable per channel (0.79) but not per tensor (0.20).

### 3.2 Dynamic quantization (`results/variants.csv`, `results/variant_latency.csv`)

| Baseline | Test acc | Size | 1 thread, batch 1 | 1 thread, batch 128 | 4 threads, batch 1 | 4 threads, batch 128 |
|---|---|---|---|---|---|---|
| FP32 | 0.9231 | 4.14 MB | 0.797 ms | 20.91 ms | 0.335 ms | 11.76 ms |
| Dynamic int8 (qnnpack) | 0.9235 | 1.32 MB (3.1×) | **0.402 ms (2.0×)** | 22.18 ms | 0.688 ms (2.1× slower) | 11.85 ms |

Accuracy is unchanged (99.8% of the test predictions are identical to FP32). The size drops 3.1× rather than 4×, because only the linear layers are quantized; `fc1` alone holds 91% of the weights.

Dynamic quantization only pays off for a single image on 1 thread: 2.0× faster. The profile explains why. For one image, 61% of the FP32 time is spent in the matrix products of the linear layers, almost all of it in `fc1`, and that step is limited by reading its 3.76 MB of weights from memory. Reading int8 weights moves 4× fewer bytes. At batch 128 the convolutions dominate, and they are not quantized, so there is no gain. On 4 threads the dynamic model was 2× slower at batch 1. Dynamic quantization also computes the activation range and quantizes the input in every call, and on this setup that overhead outweighed the gain (not investigated further).

### 3.3 Static quantization and calibration (`results/variants.csv`, `results/calibration_study.csv`, `results/static_quant_profile.csv`)

| Baseline | Test acc | Size | 1 thread, batch 1 | 1 thread, batch 128 | 4 threads, batch 1 | 4 threads, batch 128 |
|---|---|---|---|---|---|---|
| FP32 | 0.9231 | 4.14 MB | 0.797 ms | 20.91 ms | 0.335 ms | 11.76 ms |
| Static int8 (qnnpack, 500 calibration images) | 0.9252 | 1.04 MB (4.0×) | **0.334 ms (2.4×)** | 21.55 ms | **0.150 ms (2.2×)** | **6.87 ms (1.7×)** |

The static model agrees with FP32 on 99.6% of the test images. The +0.2 pt in accuracy is within noise, since 0.4% of the predictions changed in both directions. Weights and activations are now int8, so the size is 4.0× smaller, and it is faster in three of the four settings.

At batch 128 on 1 thread there is no gain, and the profile shows why. The qnnpack int8 convolutions were not faster than PyTorch's FP32 (oneDNN) convolutions on this ARM CPU: 27.2 vs 24.3 ms per batch, measured with profiler overhead. On the other hand, max-pool on int8 data was about 37× cheaper (0.27 vs 10.3 ms), so the two effects cancel out. A faster number format only helps when the int8 kernels on the target CPU are better than the FP32 ones.

**Calibration study** (baseline, static int8, test accuracy):

| Calibration set | Observed input range → int8 | HistogramObserver (default) | MinMaxObserver |
|---|---|---|---|
| (FP32 model; real test inputs lie in [−0.81, 2.02]) | — | 0.9231 | |
| real, 500 random train images (seeds 0 / 1 / 2) | [−0.81, 2.02] | 0.9252 / 0.9250 / 0.9244 | 0.9249 / 0.9253 / 0.9247 |
| real, only 10 random train images | [−0.81, 2.02] | 0.9254 | 0.9251 |
| one class only: 500 sandals | [−0.81, 2.02] | 0.9249 | 0.9252 |
| Gaussian noise N(0, 1), 500 | [−4.12, 4.09] | 0.9250 | 0.9239 |
| real 500, one image corrupted (×20) | [−16.24, 36.85] | 0.9215 | 0.9200 |
| **real images, not normalised** (pipeline mismatch) | [0.00, 1.00] | **0.7524** | **0.7533** |

**Why the calibration subset must represent real data.** Static quantization fixes the scale and zero-point of every activation once, from the values seen during calibration. At inference it no longer looks at the data. Two things can then go wrong:
- **The range is too narrow.** Real values outside it are clipped. When calibration used images without the normalisation step, the input range became [0, 1]. Real inputs lie in [−0.81, 2.02], so the background (−0.81, most pixels) was moved to 0 and bright pixels were cut at 1. Accuracy fell from 0.925 to 0.752. This is the kind of mistake that happens when the calibration data does not go through exactly the same pipeline as the production data.
- **The range is too wide.** The step becomes coarser. With noise the input step was 3× coarser, and with one corrupted image 19× coarser (scale 0.208 vs 0.011). This cost only 0–0.5 pt here.

For this model, the data was otherwise forgiving: 10 images or one class gave the same input range, because every Fashion-MNIST image already contains pure-black background and bright pixels, and the HistogramObserver ignores a single outlier better than MinMax does (0.9215 vs 0.9200). With real data that varies more (lighting, sensors, users), a calibration set that does not cover the real conditions would also give wrong ranges for the internal activations. So it should be a random sample of real inputs, from the same pipeline.

### 3.4 ONNX export and ONNX Runtime (`results/onnx_validation.csv`, `results/onnx_latency.csv`)

| Model | ONNX file | Max \|ORT − PyTorch\| | Within 1e-4 | Same class | Max \|ORT − FP64\| | Max \|PyTorch − FP64\| | Acc PyTorch / ORT |
|---|---|---|---|---|---|---|---|
| baseline | 4.14 MB | 2.48e-5 | yes | 100% | 1.01e-5 | 2.31e-5 | 0.9231 / 0.9231 |
| pruned_global90 | 4.14 MB | 2.48e-5 | yes | 100% | 1.26e-5 | 2.25e-5 | 0.9281 / 0.9281 |
| pruned_structured25 | 3.04 MB | 3.43e-5 | yes | 100% | 1.29e-5 | 3.64e-5 | 0.9295 / 0.9295 |
| distilled | 0.41 MB | 1.91e-5 | yes | 100% | 1.12e-5 | 1.81e-5 | 0.9082 / 0.9082 |

All four exports match PyTorch within 1e-4 on every one of the 10,000 test images; the logits reach about 40–46, so the relative difference is below 1e-6. Both runtimes differ from a float64 reference by about 1–4e-5, i.e. normal float32 rounding, which simply happens in a different order in each runtime. ONNX Runtime was even slightly closer to float64 than PyTorch.

**Latency, PyTorch vs ONNX Runtime** (medians in ms, all timed in the same interleaved run):

| Model | Runtime | 1 thread, batch 1 | 4 threads, batch 1 | 1 thread, batch 128 | 4 threads, batch 128 |
|---|---|---|---|---|---|
| baseline | PyTorch FP32 | 0.853 | 0.346 | 21.55 | 13.80 |
| baseline | ONNX Runtime FP32 | **0.235 (3.6×)** | **0.108** | 25.19 | 14.97 |
| baseline | ONNX Runtime 8-bit (dynamic) | **0.114 (7.5×)** | **0.102** | **12.58** | **10.87** |
| distilled | PyTorch FP32 | 0.161 | 0.135 | 9.22 | 4.72 |
| distilled | ONNX Runtime FP32 | 0.054 | 0.038 | 6.46 | 3.98 |
| distilled | ONNX Runtime 8-bit (dynamic) | 0.042 | 0.054 | 4.64 | 4.69 |

ONNX Runtime is 3–4× faster than PyTorch for single images: PyTorch's per-call overhead (Python, dispatch) is large compared with the tiny amount of work. At batch 128 the kernels dominate, and ORT FP32 was slightly slower than PyTorch for the large models. ORT's own 8-bit quantization was the fastest variant for the large models at batch 1 and at batch 128 on 1 thread, with the same accuracy (baseline 0.9231). With 4 threads and batch 128, PyTorch's static int8 model was faster (6.87 vs 10.87 ms). The table for all four models is in `results/variant_table.csv`.

### 3.5 All variants (`results/variant_table.csv`, `results/variant_tradeoffs.png`)

![variant trade-offs](results/variant_tradeoffs.png)

| Variant | Test acc | Size (MB) | gzip (MB) | 1 thread, batch 1 (ms) | 4 threads, batch 128 (ms) |
|---|---|---|---|---|---|
| baseline (FP32) | 0.9231 | 4.144 | 3.846 | 0.797 | 11.76 |
| baseline + dynamic int8 | 0.9235 | 1.318 | 0.947 | 0.402 | 11.85 |
| baseline + static int8 | 0.9252 | 1.043 | 0.679 | 0.334 | 6.87 |
| pruned global 90% | 0.9281 | 4.144 | 0.695 | 0.800 | 11.99 |
| pruned global 90% + dynamic int8 | 0.9283 | 1.318 | 0.264 | 0.403 | 12.12 |
| pruned global 90% + static int8 | 0.9296 | 1.043 | **0.167** | 0.334 | 7.07 |
| pruned structured 25% | 0.9295 | 3.041 | 2.824 | 0.587 | 8.33 |
| pruned structured 25% + dynamic int8 | 0.9295 | 0.921 | 0.655 | 0.281 | 8.30 |
| **pruned structured 25% + static int8** | **0.9301** | 0.767 | 0.505 | 0.241 | 4.39 |
| distilled (FP32) | 0.9082 | 0.413 | 0.383 | 0.161 | 4.22 |
| distilled + dynamic int8 | 0.9082 | 0.149 | 0.122 | 0.121 | 4.78 |
| **distilled + static int8** | 0.9077 | **0.110** | 0.081 | **0.102** | **1.93** |
| *ONNX Runtime: structured 25% + 8-bit* | 0.9294 | 0.768 | | 0.080 | 7.11 |
| *ONNX Runtime: distilled + 8-bit* | 0.9073 | 0.110 | | **0.042** | 4.69 |

- **Quantization stacks with both compression methods without extra accuracy loss.** Every int8 version is within 0.2 pt of its FP32 model.
- **Pruning and quantization save different things.** Global pruning plus int8 keeps the 90% zeros exactly (zero-point 0 maps 0 to 0). The dense file is still 1.04 MB, but gzip shrinks it to 0.17 MB, 25× smaller than the baseline. As in Lab 7, the zeros do not make it faster: same latency as the unpruned int8 model. Structured pruning plus int8 is both smaller and faster.
- **The student plus static int8 is the most efficient model** (0.11 MB, 0.10 ms, 6.1× faster than the baseline at batch 128 with 4 threads), at the cost of about 1.5–2.2 pt of accuracy.
- The four large models are within 0.7 pt of each other. With one run each and a seed-to-seed spread of about 0.25 pt (Lab 7), differences of a few tenths of a point between them are not meaningful.

**Deployment choice**

| Target | Typical constraints | Variant I would deploy | Why |
|---|---|---|---|
| **Cloud** | Server CPU/GPU, no tight memory limit, requests can be batched, accuracy and throughput count | **pruned structured 25% + static int8** | Highest accuracy here (0.9301) and the fastest of the large models for batches: 4.4 ms per 128 images on 4 threads, 2.7× faster than the baseline. On a server without good int8 kernels, the FP32 structured model exported to ONNX is the fallback |
| **Edge** (e.g. a Raspberry Pi-class ARM board) | 1–4 cores, ~1 GB RAM, mostly one image at a time, no Python needed | **pruned structured 25%, ONNX Runtime 8-bit** | Same accuracy (0.9294), 0.08 ms per image on 1 core (10× faster than the PyTorch baseline), 0.77 MB, and ONNX Runtime runs without PyTorch |
| **Mobile** | App download size, battery (energy per inference), one image at a time | **distilled + int8** (via ONNX Runtime Mobile) | 0.11 MB and the least compute per image (0.04–0.10 ms), so the least energy. Costs about 2 pt; if that is too much, structured 25% + int8 (0.77 MB) still fits easily in an app |
| **TinyML** (microcontroller) | ~256 KB–1 MB flash, ~256 KB RAM, no OS, integer-only arithmetic | **distilled + static int8** — the only candidate that fits | Weights about 100 KB as int8 (file 0.11 MB). The largest activation (16 × 28 × 28 after conv1) is about 12.5 KB in int8. All other models are ≥ 0.77 MB as int8. Not tested on a real microcontroller: it would still need conversion to a microcontroller runtime (e.g. TensorFlow Lite Micro) |

### 3.6 Individual project milestone

Committed in `project/` (details in `project/README.md`, `data_card.md`, `model_card.md`):

- **Data pipeline** (`project/src/pipeline.py`, same structure as Lab 4): ingest → validate → clean → split → vocabulary (train only) → audit sample → SHA256 hashes (`results/dataset_manifest.yaml`). The raw data came from a local teacher model (Qwen2.5-7B-Instruct via Ollama, `src/generate.py`): 240 requests, one per label combination, gave 2,360 lines in 40 minutes. After cleaning, 2,343 lines were kept. They were split into train 1,685 / val 210 / test_seen 210, plus test_unseen with 238 lines from 24 combinations never seen in training.
- **Trained baseline** (`project/models/baseline.pt`): a character-level GPT conditioned on 3 label tokens, 1.83M parameters. Early stopping picked step 1,300 (validation perplexity 4.26 per character).
- **`project/metrics.json`**:
  - **Perplexity:** 4.43 on seen and 4.34 on unseen test combinations, versus 4.71 / 4.61 with wrong labels.
  - **Condition accuracy of generated lines:** personality 0.38, action 0.15, relationship 0.40. The upper bound, the same classifier on real teacher lines, is 0.47 / 0.45 / 0.47.
  - **Latency:** 1.30 ms per token (limit 50 ms).
  - **Size:** 7.35 MB in FP32 (limit 5 MB, not met yet; INT8 from this lab would give about 1.8 MB).

  The lines are often ungrammatical: about 86,000 training characters are not enough for a character-level model. The next steps are generating the remaining ~4,700 lines and then the planned compression.

## 4. Conclusions

1. **8 bits are free here, below that the scale granularity decides.** With 8-bit weights the error was tiny (SQNR 35–42 dB) and accuracy did not change; even fully static int8 (weights and activations) kept 99.6% of the FP32 predictions. Each bit removed multiplies the error about 4×, so 4 bits cost 0.4–0.7 pt and 2 bits (3 levels) destroyed the model. Per-channel scales lowered the MSE 4–7× because one outlier channel in conv2 (max|W| 0.67, while most channels stay between 0.2 and 0.35) otherwise sets the step for all channels. That made the difference between 0.79 and 0.20 accuracy when only conv2 was quantized to 2 bits.
2. **Quantization always shrinks the model, but speed depends on the hardware and runtime.** Static int8 was 4× smaller and 2.2–2.4× faster for single images, but no faster for large batches on 1 thread, because qnnpack's int8 convolutions were not faster than the FP32 ones on this ARM CPU (the gain came from max-pool). Dynamic int8 helped only where reading the big `fc1` weights dominated (batch 1, 1 thread) and was slower on 4 threads. The largest single speed-up was not from quantization at all: ONNX Runtime ran single images 3–4× faster than PyTorch with outputs within 3.5e-5, and with its own 8-bit quantization 7.5× faster. Latency claims must therefore be measured on the target runtime and CPU.
3. **Calibration only needs a few images, but they must come from the real pipeline.** Ten random images, one class or even random noise gave almost the same accuracy as 500 images, because the activation ranges were nearly the same. Calibrating on images that skipped the normalisation step clipped most of the input range and cost 17 pt (0.925 → 0.752). The deployment choice follows from the constraints: structured 25% + int8 is the best overall trade-off (no accuracy loss, 2.7–10× faster depending on runtime and batch size). The distilled student + int8 is the only model small enough for a microcontroller (0.11 MB).
