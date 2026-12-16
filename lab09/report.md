# Lab 9: Benchmarking and acceleration concepts

## 1. Goal

Measure the Lab 7 Fashion-MNIST CNN like a benchmark rather than a quick timing:
- write the protocol before measuring;
- report latency percentiles and cold-start effects instead of one number;
- find where batching and extra threads stop helping;
- place matrix multiplication and element-wise addition on a roofline;
- estimate the energy and carbon of training and inference;
- check whether ONNX Runtime is really faster than PyTorch, i.e. faster by more than the run-to-run variation.

## 2. Method

**Protocol (task 1).** `protocol.md` was written and saved to the repo before any measurement. It follows the benchmark components of Ch. 12.4: workload, data, metrics, system under test, run rules and reporting rules. In short:
- **Workload:** single-sample inference of the Lab 7 baseline CNN (1,035,132 parameters, 16.79 MFLOPs per image) on the same 100 real test images (seed 42), in PyTorch (eager, `inference_mode`) and in ONNX Runtime (Lab 8 export).
- **Run rules:** warm-up 10 calls (recorded separately), 100 timed calls; threads set explicitly; 5 independent sessions per configuration (each a new process), interleaved between the runtimes; laptop plugged in and other applications closed.
- **Reporting:** p50 / p95 / p99. A difference between the runtimes only counts if it is larger than the run-to-run variation and its bootstrap 95% confidence interval excludes "no difference".

The few deviations from the protocol (8 threads on 4 vCPUs, 50 calls per point in the scaling runs, a shortened training run for CodeCarbon) are listed at the end of `protocol.md`.

**Environment.** MacBook Air with Apple M5 (4 super cores up to 4.6 GHz + 6 efficiency cores, 153 GB/s memory bandwidth, 16 GB). As in Labs 5–8, all measurements ran in the Linux ARM virtual machine on this Mac: 4 vCPUs, 3.9 GB RAM, Python 3.10.12, PyTorch 2.3.1, ONNX Runtime 1.18.0, CodeCarbon 2.4.2 (`results/versions.txt`). The VM's load average was 0.0–1.5 before each experiment (recorded in the result files). Reproduce with `bash lab09/src/run_all.sh`.

| Task | Script | Results |
|---|---|---|
| 2, 7 | `src/latency.py all`, `src/analyze.py` | `latency_sessions.json`, `latency_summary.csv`, `latency_histogram.png`, `cold_start*.{json,csv,png}`, `runtime_comparison.csv` |
| 3 | `src/scaling.py batch` | `throughput_batch.csv`, `throughput_batch.png` |
| 4 | `src/scaling.py threads` | `thread_scaling.csv`, `thread_scaling.png` |
| 5 | `src/roofline.py` | `roofline.csv`, `roofline_env.json`, `roofline.png` |
| 6 | `src/energy.py` | `energy.csv`, `energy_codecarbon_raw.json` |

## 3. Results

### 3.1 Single-sample latency and cold start (task 2)

![latency histogram](results/latency_histogram.png)

| Runtime, threads | p50 (ms) | p95 (ms) | p99 (ms) | mean ± sd (ms) | max (ms) | p50 of the 5 sessions (ms) |
|---|---|---|---|---|---|---|
| PyTorch, 1 | 0.817 | 0.864 | 0.928 | 0.821 ± 0.032 | 1.308 | 0.811 / 0.815 / 0.816 / 0.817 / 0.821 |
| ONNX Runtime, 1 | 0.230 | 0.245 | 0.267 | 0.231 ± 0.007 | 0.278 | 0.225 / 0.227 / 0.229 / 0.231 / 0.232 |
| PyTorch, 4 | 0.339 | 0.395 | 0.499 | 0.350 ± 0.029 | 0.573 | 0.336 / 0.338 / 0.339 / 0.341 / 0.342 |
| ONNX Runtime, 4 | 0.104 | 0.127 | 0.162 | 0.110 ± 0.015 | 0.243 | 0.104 / 0.104 / 0.104 / 0.105 / 0.105 |

(Pooled over 5 sessions × 100 calls = 500 calls per configuration.)

- **The distributions have a narrow body and a long right tail.** With 1 thread, p95 is only 6% above p50, but the slowest call (1.31 ms) is 60% slower than the median. That tail is what users notice, which is why a single average would hide it.
- **The 4-thread runs show a second peak** about 20% above the main one (around 0.39 ms for PyTorch and 0.127 ms for ONNX Runtime). It pushes p95 up much more than with 1 thread (+17–22% vs +6%). A likely cause, not verified, is the scheduling of 4 threads on vCPUs whose physical core (super or efficiency) the VM cannot see. For a predictable latency, 1 thread is the safer setting.

![cold start](results/cold_start.png)

**Cold start** (`cold_start_summary.csv`, 5 new processes per runtime, first 20 calls):

| | PyTorch | ONNX Runtime |
|---|---|---|
| Start-up: Python + `import torch` (median) | 0.31 s | 0.31 s |
| Load model / create session (median) | 5.1 ms | 1.7 ms |
| First call (median of 5 new processes) | 1.42 ms (1.7× steady state) | 0.31 ms (1.3×) |
| Second call | 0.87 ms (1.07×) | 0.24 ms (1.06×) |
| Calls 3–20 | 0.83 ms (1.02×) | 0.23 ms (1.02×) |
| Steady-state p50 | 0.816 ms | 0.229 ms |

- **Warm-up effect.** The first call is clearly slower: memory allocation, kernel selection and cold caches. From the second call on, latency is within 7% of the steady state, so the 10 warm-up calls of the protocol are enough.
- **Very first process.** The first PyTorch call of the very first session, the first process after the VM had been idle, took **13.9 ms**, 17× the steady state. In the other sessions it took 1.4–3.1 ms. A system that has been idle pays the most.
- **Start-up dominates.** For a process that starts, answers once and exits, the 0.31 s of imports is worth about 380 PyTorch inferences or 1,300 ONNX Runtime inferences. Keeping a warm, long-running process matters far more than the speed of one call.

### 3.2 Throughput vs batch size (task 3)

![throughput](results/throughput_batch.png)

| Batch | 1 | 2 | 4 | 8 | 16 | 32 | 64 | 128 |
|---|---|---|---|---|---|---|---|---|
| Images/s, 1 thread | 1,198 | 2,172 | 3,317 | 4,383 | 5,477 | 6,108 | **6,320** | 6,286 |
| Images/s, 4 threads | 3,054 | 4,375 | 6,767 | 8,656 | 10,754 | **11,816** | 11,799 | 11,550 |

- **Where it stops improving.** Throughput stops improving at **batch 64 with 1 thread** (32 → 64 adds 3.5%, 64 → 128 loses 0.5%) and at **batch 32 with 4 threads** (32 → 64 −0.1%, then −2%). Batching first spreads the fixed cost of a call over more images: Python dispatch, launching each operator and reading the weights. Once that cost is negligible, the time grows in proportion to the batch, so throughput is flat.
- **What limits the plateau.** At the 1-thread plateau the CNN computes 6,320 × 16.79 MFLOPs = **106 GFLOP/s**, which is 88% of what a large matrix multiplication reaches on one core (120 GFLOP/s, §3.4). It is compute-bound. With 4 threads the plateau (198 GFLOP/s) reaches only 51% of the 4-thread matmul rate, for the reason explained in §3.3.
- **Latency cost.** Batching makes each request wait: one image takes 0.33 ms (4 threads), a batch of 32 takes 2.7 ms. So batch 32 is right for offline throughput, not for interactive single requests.

### 3.3 Thread scaling (task 4)

![thread scaling](results/thread_scaling.png)

| Threads | 1 | 2 | 4 (= max, all vCPUs) | 8 (2 per vCPU) |
|---|---|---|---|---|
| Batch 1: time (ms) | 0.797 | 0.534 | 0.325 | 4.875 (rounds 1.66–4.92) |
| Batch 1: speed-up (ideal) | 1.00 (1) | 1.49 (2) | **2.45** (4) | 0.16 (8) |
| Batch 64: time (ms) | 10.18 | 7.11 | 5.40 | 8.59 |
| Batch 64: speed-up (ideal) | 1.00 (1) | 1.43 (2) | **1.89** (4) | 1.19 (8) |

- **Sub-linear scaling.** 4 threads give 2.45× (61% efficiency) for one image and only 1.89× (47%) for batch 64. By Amdahl's law, this means about 79% (batch 1) and 63% (batch 64) of the time is parallelised. For comparison, the matmul alone scales 3.3× from 1 to 4 threads (§3.4).
- **Why batch 64 scales worse.** At batch 1 most of the time is the `fc1` matrix-vector product: 61% in the Lab 8 profile, and it splits well over threads. At large batches a big part of the time is the max-pool and element-wise operations (26% of the batch-128 time in the Lab 8 profile), which do not parallelise as well.
- **More threads than cores is harmful.** With 8 threads on 4 vCPUs, threads wait for each other and are switched in and out. One image became **6× slower** than with 1 thread (4.9 ms) and very unstable (1.7–4.9 ms between rounds). The rule is not to set more threads than cores.

### 3.4 Roofline (task 5)

![roofline](results/roofline.png)

**Peaks.**
- **Memory bandwidth:** Apple publishes **153 GB/s** for the M5.
- **Compute:** Apple publishes no CPU FLOP/s, so the peak is derived and stated as an assumption: 32 FP32 FLOP per cycle per core (4 × 128-bit NEON FMA units = 4 × 4 lanes × 2) × 4.608 GHz (published maximum of the super cores) = **147 GFLOP/s per core, 590 GFLOP/s for the 4 vCPUs**.
- **Ridge point:** 590 / 153 = **3.9 FLOP/byte**.
- The M5's matrix unit (SME), which Apple's own libraries use, is not available inside the VM (it is not among the CPU features the VM shows), so it is not part of the peak.
- `torch.mm` here is a true float32 product (relative error 6e-7 against float64), unlike the reduced-precision `nn.Linear` path found in Lab 7.

| Workload | Intensity (FLOP/byte) | 1 thread | 4 threads | Class |
|---|---|---|---|---|
| matmul n = 128 | 21 | 107 GFLOP/s (73% of peak) | 289 GFLOP/s (49%) | compute-bound |
| matmul n = 512 | 85 | 119 GFLOP/s (81%) | **396 GFLOP/s (67%)** | compute-bound |
| matmul n = 2048 | 341 | **120 GFLOP/s (81%)** | 388 GFLOP/s (66%) | compute-bound |
| add, N = 2²⁰ (12 MB, fits in cache) | 0.083 | 123 GB/s | 360 GB/s (above DRAM peak: cache) | memory-bound |
| add, N = 2²⁶ (768 MB, from DRAM) | 0.083 | 106 GB/s (69% of 153) | **107 GB/s (70%)** | memory-bound |

(All sizes are in `roofline.csv`; n = 256 and 1024 lie between the shown values.)

**Classification and evidence.**
- **Matrix multiplication** has an intensity of n/6 FLOP/byte (21–341), far right of the ridge point, so it is **compute-bound**. The measurements agree: GFLOP/s stays flat from n = 256 to 2048 at 65–81% of the compute peak, while the memory traffic it needs is tiny (≤ 14 GB/s).
- **Element-wise add** has 1 FLOP per 12 bytes (0.083), far left of the ridge point, so it is **memory-bound**. It reaches only 9 GFLOP/s, 1.5% of the compute peak. The decisive evidence: for arrays larger than the caches, **4 threads are no faster than 1** (107 vs 106 GB/s), because the limit is memory bandwidth, not arithmetic. Only when the data fits in the caches (N ≤ 2²²) do more threads help, and then the "bandwidth" exceeds the DRAM peak, because it is cache bandwidth.
- **Our CNN's layers** fall on both sides. At batch 1, `fc1` reads 3.76 MB of weights for 1.88 MFLOPs, an intensity of 0.5, which is memory-bound if the weights come from DRAM. This is why int8 weights helped most at batch 1 in Lab 8. At batch 128 the same weights are reused 128 times and the convolutions dominate, so it is compute-bound, matching the 88% of matmul speed in §3.2.

### 3.5 Energy and carbon (task 6)

| Run | Work | Duration | Energy | CO₂-eq |
|---|---|---|---|---|
| Training | 4 epochs × 55,000 images (Lab 7 baseline, 4 threads) | 75.7 s | 0.92 Wh (3.3 kJ) | 0.58 g |
| Training, full Lab 7 run (10 epochs), **extrapolated** | | ≈ 190 s | ≈ 2.3 Wh (8.3 kJ) | ≈ 1.46 g |
| Inference | 10,000 test images one by one (1 thread) | 8.3 s | 0.10 Wh (365 J) | 0.064 g |
| Inference, per image | | 0.83 ms | **0.037 J** | 6.4 µg |

On these numbers, one full training run costs as much energy as about **230,000 single-image predictions**. For a model that serves many users, the inference energy overtakes the training energy after a few hundred thousand requests (Ch. 18.3.4).

**Why these are only estimates:**
1. **No power measurement at all.** In the VM, CodeCarbon could neither identify the CPU (it reports "Unknown") nor read power counters. It therefore assumed a fixed CPU power of **42.5 W**, its fallback value, for both runs: the 1-thread inference and the 4-thread training. The energy is effectively 42.5 W × time, so a run that uses fewer cores gets no credit. Apple publishes no CPU power figure for the M5, so the true value is unknown and could be very different.
2. **RAM power is a rule of thumb:** 3/8 W per GB × 3.8 GB of VM memory = 1.43 W, not measured.
3. **Carbon intensity:** 633 g CO₂/kWh is CodeCarbon's annual average for Poland. It is not the real grid mix at the time of the run, and not the source that actually charged this laptop.
4. **Missing parts:** the rest of the Mac (display, SoC uncore, the host side of the VM), idle power, and the embodied carbon of making the hardware are not included.

So the numbers are useful for comparing runs on the same assumptions and for orders of magnitude (watt-hours, not kilowatt-hours). They are not absolute measurements.

### 3.6 PyTorch vs ONNX Runtime (task 7)

Same protocol for both: same images and threads; 5 interleaved sessions × 100 calls each, every session a new process (`runtime_comparison.csv`).

| Threads | PyTorch p50 | ONNX Runtime p50 | Difference | Ratio (95% bootstrap CI) | Run-to-run variation (range of session p50s) | Exceeds variation? |
|---|---|---|---|---|---|---|
| 1 | 0.816 ms | 0.229 ms | 0.587 ms | **3.56× (3.53–3.61)** | ≤ 0.010 ms (CV 0.4–1.2%) | **yes**, 59× larger than the range |
| 4 | 0.339 ms | 0.104 ms | 0.235 ms | **3.25× (3.23–3.27)** | ≤ 0.005 ms (CV 0.6–0.7%) | **yes**, 44× larger than the range |

The difference is far beyond run-to-run variation: every ONNX Runtime session was faster than every PyTorch session, and the confidence intervals are narrow and far from 1. ONNX Runtime also has the better tail: with 1 thread its p99 is 0.27 ms against 0.93 ms.

The conclusion only holds for single-sample inference of this small model. Here, PyTorch's per-call overhead (Python and operator dispatch) is a large part of 0.8 ms. In Lab 8, at batch 128, ONNX Runtime FP32 was not faster than PyTorch. Both runtimes ran in the same VM, so the ratio is more trustworthy than the absolute times.

## 4. Conclusions

1. **One number is not a benchmark.**
   - The median single-sample latency was very stable between sessions (CV ≤ 1.2%), but the tail was not: the 4-thread runs had a second peak 20% slower, the slowest calls were up to 60% above the median, and the first call of a freshly started, idle system took 13.9 ms instead of 0.82 ms.
   - Reporting p50, p95 and p99, recording warm-up calls separately and repeating whole sessions made these effects visible.
   - It also allowed a statistically clear verdict: ONNX Runtime is 3.6× faster than PyTorch for single images, a gap about 59 times larger than the run-to-run variation.
2. **Batching and threads help only until the hardware limit or overheads take over.**
   - Throughput stopped rising at batch 64 on 1 thread and batch 32 on 4 threads. There the CNN runs at 106 GFLOP/s on one core, 88% of the matmul rate, i.e. compute-bound.
   - Threads scaled sub-linearly, 2.45× (batch 1) and 1.89× (batch 64) on 4 vCPUs, because max-pool and element-wise operations parallelise poorly.
   - Oversubscribing with 8 threads on 4 vCPUs made single-image inference 6× slower.
3. **The roofline explains which optimisation can help.**
   - Matrix multiplication (21–341 FLOP/byte) is compute-bound at 65–81% of the derived compute peak.
   - Element-wise add (0.083 FLOP/byte) is memory-bound: it reaches 70% of the M5's 153 GB/s, and adding threads does not help once the data no longer fits in the caches.
   - For our model this means: at batch 1 the weight reading of `fc1` is the bottleneck, so smaller (int8) weights help, as Lab 8 showed. At large batches compute is the limit.
   - Energy could only be estimated: CodeCarbon assumed a fixed 42.5 W in the VM. It gave about 2.3 Wh for a full training run and 0.037 J per prediction. These numbers support comparisons and orders of magnitude, not absolute claims.

Sources for the hardware figures: Apple, MacBook Air technical specifications (M5: 4 super + 6 efficiency CPU cores, 153 GB/s memory bandwidth); Eclectic Light Company, "CPU core frequencies updated for all current Apple silicon Macs" (13 April 2026; M5 super cores up to 4,608 MHz, efficiency cores up to 3,048 MHz). The 32 FLOP/cycle per core is an assumption, not an Apple figure.
