# Lab 7: Compression: pruning and distillation

## 1. Goal

Train an oversized CNN on Fashion-MNIST and make it smaller in two ways. First, by pruning: unstructured magnitude pruning (global and per layer) at several sparsity levels, and structured pruning that removes whole filters. Second, by knowledge distillation into a student with about 10× fewer parameters. Then check what each method really saves: accuracy, parameters, size on disk, FLOPs, latency and (as an estimate) energy, and in particular whether removing weights also makes the model faster on a CPU.

## 2. Method

**Environment.** Python 3.10.12, PyTorch 2.3.1, torchvision 0.18.1 (versions in `results/versions.txt`). As in Labs 5 and 6, all results were measured in the Linux ARM virtual machine on the MacBook (4 vCPUs, 3.9 GB RAM, CPU only), not directly in macOS. Training uses 4 threads. All results are reproduced with `bash lab07/src/run_all.sh` (it uses the repo `.venv`; set `PY=...` to use another Python). Every training run saves its state after each epoch, so the script can be started again after an interruption and continues where it stopped (`--budget` limits one call to a number of seconds; it was needed because the VM shell stops commands after 3 minutes).

**Data.** Fashion-MNIST with the same normalisation and the same 55,000 / 5,000 / 10,000 train/validation/test split (seed 42) as Labs 3 and 6. The images are kept in memory as normalised tensors instead of going through a DataLoader with transforms: the values are identical, but it removes the data-loading cost that took about a third of the epoch in Lab 6.

**Models (`src/models.py`).** One CNN family: conv 3×3 (1 → c1) → ReLU → max-pool → conv (c1 → c2) → ReLU → max-pool → conv (c2 → c3) → ReLU → flatten → Linear (c3·49 → hidden) → ReLU → Linear (hidden → 10).

| Model | c1, c2, c3, hidden | Parameters | FLOPs per image |
|---|---|---|---|
| Oversized baseline (teacher) | 32, 64, 128, 150 | 1,035,132 | 16.79 M |
| Student | 16, 32, 32, 56 | 102,482 (9.9%) | 3.11 M (18.5%) |

FLOPs are counted as in Lab 3: 2 per multiply-accumulate, convolutions and linear layers only. 91% of the baseline's weights are in `fc1` (6272 × 150), but most of its FLOPs are in the convolutions.

**Training (`src/jobs.py`).** Baseline and students: Adam, lr 1e-3, batch 128, 10 epochs, cross-entropy. The final weights after epoch 10 are used (no selection on the test set).

**Unstructured pruning (task 2, `src/pruning.py`).** The pruned weights are the weights of the 3 conv layers and 2 linear layers (1,034,748 weights); biases are kept. Weights are ranked by |w| and the smallest are set to zero by a mask:
- **global**: one ranking over all layers together, so each layer ends up with a different sparsity;
- **layer-wise**: the same sparsity inside every layer.

Targets: 0, 25, 50, 75, 90, 95%. Each pruned model is fine-tuned for 3 epochs (Adam, lr 3e-4, batch 128) with the mask fixed: after every optimizer step the mask is applied again, so pruned weights stay exactly zero (checked: the non-zero counts after fine-tuning match the targets exactly). Because fine-tuning alone also changes accuracy, the baseline was also fine-tuned for the same 3 epochs without pruning (**control**, 0% in the tables). Accuracy is reported before fine-tuning ("one-shot") and after.

**Structured pruning.** In every conv layer, 10%, 25% or 50% of the filters with the smallest L2 norm are removed. Removing a filter also removes the matching input channel of the next conv layer, and for `conv3` the 49 matching input columns of `fc1`. The result is a new, smaller dense CNN (e.g. 50%: c = 16, 32, 64), fine-tuned like above. This removes 10.9%, 26.6% and 52.2% of the weights.

**Distillation (task 4).** Teacher = the trained baseline. Loss = α · CE(student, labels) + (1 − α) · T² · KL, with T = 4 and α = 0.5, where the KL term compares softmax(teacher/T) and softmax(student/T). I used the standard direction KL(teacher ‖ student) from Hinton et al. (`F.kl_div` with the student's log-probabilities as input); the manual writes the two arguments in the other order. The teacher's logits for the 55k training images are computed once and reused (there is no augmentation, so they are the same as computing them in every batch). The student is trained with and without the teacher, 3 seeds each; the same seed gives the same initial weights and the same batch order in both versions.

**Measurements (task 3, `src/measure.py`).**
- **Size on disk:** the `state_dict` saved with `torch.save` (dense, zeros included); the same with pruned weights stored as sparse COO and as CSR tensors; and the dense file compressed with gzip.
- **Latency:** inference mode, real test images, batch 1 and batch 128, on 1 thread and on 4 threads. For one setting, all models are timed in 5 interleaved rounds (model A, B, C, …, then again), so a slow phase of the VM affects every model equally (the VM speed drifted in Lab 6). Each measurement is the median of 100 calls (batch 1) or 15 calls (batch 128) after warm-up. The table reports the median of the 5 rounds; min and max are in `results/latency.csv`.
- **Sparse kernel benchmark:** `fc1` of the baseline, pruned to 0–99%, run as a dense layer and as sparse COO/CSR matrix products (1 thread).
- **Energy:** the VM has no access to power counters, so energy was not measured. As a proxy, energy per image is taken as proportional to busy CPU time on one core (1-thread latency at batch 128), relative to the baseline. This is an estimate, not a measurement.

## 3. Results

### 3.1 Baseline (`results/jobs/baseline.json`)

| Test accuracy | Parameters | Size (dense .pt) | FLOPs | Latency, 1 thread, batch 1 | Latency, 1 thread, batch 128 | Training (10 epochs) |
|---|---|---|---|---|---|---|
| **0.9231** | 1,035,132 | 4.14 MB | 16.79 M | 0.794 ms | 21.81 ms | 217.5 s |

The model is clearly oversized for the task: after 10 epochs the training accuracy is 0.969 and the validation accuracy 0.928.

### 3.2 Magnitude pruning (`results/pruning_results.csv`, `results/sparsity_curves.png`)

![sparsity curves](results/sparsity_curves.png)

| Method | Weights removed | Non-zero parameters | One-shot test acc | After fine-tune | vs control (0.9284) |
|---|---|---|---|---|---|
| Baseline | 0% | 1,035,132 | 0.9231 | — | — |
| Control: fine-tune only | 0% | 1,035,132 | 0.9231 | 0.9284 | 0 |
| Global | 25% | 776,445 | 0.9232 | 0.9297 | +0.13 pt |
| Global | 50% | 517,758 | 0.9243 | 0.9308 | +0.24 pt |
| Global | 75% | 259,071 | 0.9185 | **0.9309** | +0.25 pt |
| Global | 90% | 103,859 | 0.8750 | 0.9281 | −0.03 pt |
| Global | 95% | 52,121 | 0.7648 | 0.9233 | −0.51 pt |
| Layer-wise | 25% | 776,445 | 0.9210 | 0.9288 | +0.04 pt |
| Layer-wise | 50% | 517,758 | 0.8308 | 0.9287 | +0.03 pt |
| Layer-wise | 75% | 259,071 | 0.6062 | 0.9200 | −0.84 pt |
| Layer-wise | 90% | 103,859 | 0.1612 | 0.8755 | −5.29 pt |
| Layer-wise | 95% | 52,121 | 0.0594 | 0.8312 | −9.72 pt |
| Structured, 10% filters | 10.9% | 922,541 | 0.9199 | 0.9291 | +0.07 pt |
| Structured, 25% filters | 26.6% | 759,484 | 0.8876 | 0.9295 | +0.11 pt |
| Structured, 50% filters | 52.2% | 495,356 | 0.7996 | 0.9219 | −0.65 pt |

Each setting was run once. Between seeds, the student's test accuracy varied by about 0.25 pt (§3.4), so differences of a few tenths of a point are not meaningful.

- **Fine-tuning matters more than anything else at high sparsity.** Global 95% falls to 0.765 one-shot and recovers to 0.923 after 3 epochs.
- **The control is needed.** Fine-tuning without pruning already adds 0.5 pt (0.9231 → 0.9284). Compared with the plain baseline, every global model up to 95% looks "as good or better"; compared with the control, global pruning is free up to 90% and costs 0.5 pt at 95%.
- **Global is much better than layer-wise at high sparsity**, because of how the sparsity is distributed (`results/global_layer_sparsity.csv`):

| Global target | conv1 (288 w.) | conv2 | conv3 | fc1 (940,800 w.) | fc2 |
|---|---|---|---|---|---|
| 75% | 8.7% | 39.4% | 45.9% | 78.1% | 37.1% |
| 90% | 13.9% | 65.5% | 72.3% | 91.9% | 70.1% |
| 95% | 21.2% | 78.1% | 84.2% | 96.2% | 81.1% |

Global ranking takes most weights from the huge, redundant `fc1` and almost none from `conv1`. Layer-wise pruning removes 95% of `conv1` as well, which leaves 14 of its 288 weights: 21 of its 32 filters become completely zero (`results/maxpool_data_dependence.csv`), so most of the input features are lost before fine-tuning can help.

### 3.3 Latency, size and why sparsity does not mean speed (`results/latency.csv`, `results/model_sizes.csv`, `results/sparse_kernel_bench.csv`)

**Latency (median, ms):**

| Model | 1 thread, batch 1 | 1 thread, batch 128 | 4 threads, batch 1 | 4 threads, batch 128 | Speed-up (1 thread, batch 1) |
|---|---|---|---|---|---|
| Baseline | 0.794 | 21.81 | 0.357 | 13.33 | 1.00× |
| Global 90% | 0.796 | 21.78 | 0.363 | 13.61 | 1.00× |
| Global 95% | 0.795 | 21.93 | 0.358 | 13.58 | 1.00× |
| Layer-wise 90% | 0.791 | 19.31 | 0.360 | 13.45 | 1.00× |
| Layer-wise 95% | 0.789 | 17.97 | 0.361 | 12.27 | 1.01× |
| Structured 10% | 0.715 | 19.33 | 0.334 | 12.52 | 1.11× |
| Structured 25% | 0.588 | 15.51 | 0.280 | 9.12 | 1.35× |
| Structured 50% | 0.403 | 9.75 | 0.197 | 5.85 | **1.97×** |
| Student | 0.162 | 9.27 | 0.131 | 4.78 | **4.92×** |

All 10 unstructured models have a latency between 0.789 and 0.798 ms at batch 1 on 1 thread, the same as the baseline (0.794 ms), even at 95% zeros. Structured pruning gives a real speed-up because the model really becomes smaller: at 50% of the filters it does 28% of the FLOPs and is 2.0× (batch 1) to 2.2× (batch 128) faster.

**Size on disk (global pruning; MB = 10⁶ bytes):**

| Sparsity | Non-zero params | Dense .pt | Sparse COO | Sparse CSR | Dense .pt + gzip |
|---|---|---|---|---|---|
| 0% | 1,035,132 | 4.14 | 22.18 | 12.43 | 3.85 |
| 50% | 517,758 | 4.14 | 11.56 | 6.22 | 2.24 |
| 75% | 259,071 | 4.14 | 6.00 | **3.11** | 1.30 |
| 90% | 103,859 | 4.14 | 2.51 | 1.25 | 0.70 |
| 95% | 52,121 | 4.14 | 1.30 | 0.63 | 0.47 |
| Structured 50% | 495,356 | 1.99 | — | — | 1.85 |
| Student | 102,482 | 0.41 | — | — | 0.38 |

The dense file is 4.14 MB at every sparsity: a zero is still a 4-byte float. A sparse format stores the non-zero values plus their positions. PyTorch uses 8-byte (int64) indices, so CSR needs about 12 bytes per non-zero weight (4 for the value + 8 for the column) instead of 4 bytes per weight, and is only smaller than dense when fewer than about 1/3 of the weights are left (sparsity above ~67%); here the first smaller point is 75% (3.11 MB). COO stores one index per dimension (2 for a linear layer, 4 for a conv filter), so it needs even higher sparsity. gzip of the dense file also shrinks with sparsity, because long runs of zeros compress well.

**Sparse kernels for `fc1` (1 thread, median ms):**

| Sparsity | Batch 1: dense | Batch 1: CSR | CSR vs dense | Batch 128: dense | Batch 128: CSR | CSR vs dense |
|---|---|---|---|---|---|---|
| 0% | 0.148 | 5.46 | 0.03× | 1.19 | 14.12 | 0.08× |
| 75% | 0.150 | 1.46 | 0.10× | 1.19 | 3.92 | 0.30× |
| 90% | 0.151 | 0.59 | 0.26× | 1.19 | 1.66 | 0.72× |
| 95% | 0.153 | 0.30 | 0.51× | 1.22 | 0.85 | **1.42×** |
| 99% | 0.152 | 0.06 | **2.46×** | 1.19 | 0.18 | **6.76×** |

COO behaves like CSR, slightly slower (full table in the CSV).

**Why unstructured sparsity rarely speeds up dense CPU kernels.**
1. A pruned model still runs the same dense convolution and matrix-multiplication kernels with the same shapes. They multiply every weight, zero or not, so the work is exactly the same. The dense time of `fc1` is flat at 1.19 ms from 0% to 99%.
2. Dense kernels are fast because they read contiguous memory, use SIMD and reuse cached data in tiles. A sparse kernel has to read an index for every non-zero and then jump to a scattered position in the input. This irregular access is much slower per multiplication: at 0% sparsity CSR is 12× (batch 128) to 37× (batch 1) slower than dense. So the sparse kernel only wins when almost all the work disappears: here only from about 95% (batch 128) or 99% (batch 1). The fewer multiplications listed in `MFLOPs_nonzero` (e.g. 5.04 M instead of 16.79 M at global 90%) are therefore only theoretical on this hardware.
3. In practice the speed-up needs hardware or kernels that support a specific pattern (e.g. 2:4 sparsity on newer NVIDIA GPUs), or structured pruning, which simply produces a smaller dense model.

**Two honest notes on the measurements.**
- **The layer-wise models at 90–95% look 11–18% faster at batch 128 on 1 thread** (19.3 and 18.0 ms vs 21.8 ms), even though they run the same kernels. The time of the conv layers is the same, but the first max-pool is faster (`src/measure.py pool_check`). The max-pool kernel's speed depends on the data: on the same tensor shape it takes 2.1 ms on all zeros, 5.9 ms on the baseline's real activations and 9.1 ms when the same values are shuffled into random order. Layer-wise pruning kills 21 of the 32 `conv1` filters (95%), so whole feature maps are zero and the max-pool takes 3.1 ms instead of 5.9 ms. This is a side effect of the data, not a saving of multiplications, and it is bought with a large loss of accuracy (0.831).
- **On this ARM VM, PyTorch's `nn.Linear` path (oneDNN) seems to compute with reduced internal precision.** Compared with a float64 reference, its largest error is up to 4 × 10⁻² for outputs of magnitude up to about 10. A plain float32 matrix product of the same weights has errors of at most 7 × 10⁻⁶, but is 2× slower at batch 128 (2.31 ms vs 1.19 ms). This affects every model in the same way, so the comparisons are fair, but absolute times are not those of strict float32.

### 3.4 Distillation (`results/distillation_results.csv`, `results/distillation_curves.png`)

![distillation curves](results/distillation_curves.png)

| Student (102,482 params, 0.41 MB) | CE only | Distilled (T = 4, α = 0.5) |
|---|---|---|
| Test accuracy, mean ± sd over 3 seeds | **0.9114 ± 0.0025** | 0.9090 ± 0.0014 |
| Test accuracy per seed (1, 2, 3) | 0.9121, 0.9086, 0.9135 | 0.9082, 0.9107, 0.9082 |
| Best validation accuracy (mean) | 0.9181 | 0.9123 |
| Test cross-entropy (mean) | **0.252** | 0.300 |
| Agreement with the teacher's predictions (test) | 0.933 | **0.942** |
| Mean confidence (max softmax, test) | 0.927 | 0.950 |
| Latency, 1 thread, batch 1 (seed 1) | 0.162 ms | 0.161 ms |
| Training time, 10 epochs (mean) | 68.9 s | 72.7 s + teacher (217.5 s) |

The teacher reaches 0.9231. With the manual's settings, **distillation did not improve the student**: the distilled student is 0.24 pt worse on average and better than the plain student in only 1 of 3 seeds. Validation accuracy (mean of 3 seeds) is lower in every epoch: 83.9% vs 85.1% after epoch 1, and 91.2% vs 91.6% after epoch 10. The gap gets smaller, but does not close in 10 epochs. Distillation did change the student: it agrees more often with the teacher (94.2% vs 93.3% of the test images), so it really copies the teacher's behaviour. But it is also more confident (0.950 vs 0.927 mean confidence) while being slightly less accurate, which is why its test loss is clearly higher (0.300 vs 0.252).

Possible reasons (not tested separately): the teacher is only 1.2 pt better than the student, so there is little extra knowledge to transfer; the teacher reached 96.9% training accuracy in its last epoch, so on most training images its soft targets mostly repeat the labels; 10 epochs may be too short (distillation is often trained longer); and T and α were fixed by the manual, not tuned. Distillation also costs more: the teacher has to be trained first, and its outputs have to be computed for the whole training set.

What does work is the **small student itself**. With 9.9% of the parameters, 10% of the size and 18.5% of the FLOPs, it is only 1.2 pt below the teacher and 4.9× faster at batch 1. At batch 128 it is only 2.4× faster (9.27 vs 21.81 ms), less than its FLOPs suggest, because the element-wise layers (ReLU, max-pool) do not shrink as much as the convolutions.

### 3.5 Summary by the Chapter 9 efficiency pillars (`results/summary_table.csv`)

| Model | Test acc | **Data:** training samples processed | **Model:** parameters (non-zero) | **Model:** best size on disk | **Compute:** MFLOPs executed (non-zero only) | **Compute:** latency 1 thread, batch 1 / 128 (ms) | **Energy:** proxy, relative | **Energy:** training time |
|---|---|---|---|---|---|---|---|---|
| Baseline | 0.9231 | 0.55 M | 1,035,132 | 4.14 MB (dense) | 16.79 | 0.794 / 21.81 | 1.00 | 217.5 s |
| Global 90% | 0.9281 | 0.715 M | 103,859 | 1.25 MB (CSR) | 16.79 (5.04) | 0.796 / 21.78 | 1.00 | baseline + 69.1 s |
| Global 95% | 0.9233 | 0.715 M | 52,121 | 0.63 MB (CSR) | 16.79 (3.15) | 0.795 / 21.93 | 1.01 | baseline + 63.8 s |
| Layer-wise 90% | 0.8755 | 0.715 M | 103,859 | 1.25 MB (CSR) | 16.79 (1.68) | 0.791 / 19.31 | 0.89* | baseline + 67.4 s |
| Structured 25% | **0.9295** | 0.715 M | 759,484 | 3.04 MB (dense) | 9.88 | 0.588 / 15.51 | 0.71 | baseline + 44.6 s |
| Structured 50% | 0.9219 | 0.715 M | 495,356 | 1.99 MB (dense) | 4.78 | 0.403 / 9.75 | 0.45 | baseline + 23.4 s |
| Student, CE only | 0.9114 (3 seeds) | 0.55 M | 102,482 | 0.41 MB (dense) | 3.11 | 0.162 / 9.27 | 0.42 | 68.9 s |
| Student, distilled | 0.9090 (3 seeds) | 1.155 M (incl. teacher) | 102,482 | 0.41 MB (dense) | 3.11 | 0.161 / 9.45 | 0.43 | 72.7 s + teacher 217.5 s |

- **Data** counts all training images processed, including the steps a model depends on: a pruned model is the baseline (10 epochs) plus 3 fine-tuning epochs; the distilled student is its own 10 epochs plus the teacher's 10 epochs plus one teacher pass over the training set. No method needs new data, but pruning and distillation both need extra passes over it.
- **Energy:** the proxy is the 1-thread latency at batch 128 relative to the baseline (an estimate, see §2). *The 0.89 of layer-wise 90% comes from the max-pool data effect in §3.3, not from fewer multiplications. Training times are wall-clock on the VM with 4 threads; they are noisy: the six student runs did the same amount of work but took 62.5–84.6 s.

## 4. Conclusions

1. **Magnitude pruning can remove most of the weights of an oversized model without losing accuracy, if the sparsity is distributed sensibly and the model is fine-tuned.** With one global threshold, 90% of the weights were removed with the same test accuracy as the control (0.9281 vs 0.9284), and 95% cost 0.5 pt. Global pruning takes the weights mostly from the huge, redundant `fc1` (96% sparse at 95%) and spares `conv1` (21%). Layer-wise pruning forces every layer to the same sparsity. At 95% it left 14 weights in `conv1` and 21 of its 32 filters were dead, so accuracy fell to 0.831. Fine-tuning is essential: global 95% went from 0.765 one-shot to 0.923 after 3 epochs. The fine-tuning control was necessary to judge this fairly: 3 extra epochs alone added 0.5 pt, so the plain baseline would have made pruning look better than it is.
2. **Smaller storage is not the same as faster inference.** None of the 10 unstructured models was faster than the baseline at batch 1 (0.789–0.798 ms vs 0.794 ms), because dense kernels multiply the zeros as well. The size only went down when the weights were stored in a sparse format, and with int64 indices this only pays off above about 67% sparsity. A sparse kernel only beat the dense one at 95% (batch 128) or 99% (batch 1) sparsity, even for the largest layer alone. Structured pruning did give real speed, because the model becomes a smaller dense network: 50% of the filters removed made it 2.0× faster at batch 1 for −0.65 pt, and 25% made it 1.35× faster with no loss. FLOPs are also only an approximation of speed. One layer-wise model looked 18% faster only because its zero feature maps made the max-pool faster, and the student with 18.5% of the FLOPs was only 2.4× faster at batch 128.
3. **The small student was the most efficient model, but distillation did not make it better.** The 102k-parameter student has 10% of the size and is 4.9× faster at batch 1, for 1.2 pt less accuracy than the teacher. Training it with the teacher (T = 4, α = 0.5) made it copy the teacher more (agreement 94.2% vs 93.3%), but its accuracy was 0.9090 ± 0.0014 against 0.9114 ± 0.0025 without the teacher, and it became more over-confident. Here the teacher is only slightly better than the student and already fits its training data well (96.9% training accuracy), so its soft labels probably add little, and the training is short. To show a benefit, the next step would be to train longer and tune T and α. For deployment on this CPU, the best trade-offs in this lab are structured pruning at 25% (no loss, 1.35× faster) and the student (much faster and smaller, small loss).
