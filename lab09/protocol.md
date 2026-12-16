# Lab 9 benchmark protocol

Written before any measurement was taken (task 1). The checklist follows the benchmark components of Reddi Ch. 12.4: the task and model, the dataset, the metrics, the system under test, the run rules and the reporting rules. Anything that changes after measuring starts is listed at the end under "Deviations".

## 1. Workload
- **Task:** single-sample inference (batch 1) for Fashion-MNIST image classification.
- **Model:** the Lab 7 baseline CNN: 1,035,132 parameters, FP32, 16.79 MFLOPs per image. Weights from `lab07/checkpoints/baseline_final.pt`, test accuracy 0.9231.
- **Runtimes:**
  - PyTorch 2.3.1 in eager mode, `model.eval()` and `torch.inference_mode()`;
  - ONNX Runtime 1.18.0 (CPU execution provider) on the Lab 8 ONNX export of the same model, opset 17. Lab 8 checked that it matches PyTorch within 3.5e-5.

## 2. Data
- **Inputs:** real Fashion-MNIST test images, normalised exactly as in training (Labs 3–8). No random tensors are used for the model benchmarks.
- **Selection:** the same 100 test images for every run, chosen with seed 42. Timed call *i* always uses image *i*.

## 3. Metrics
- **Latency:** wall-clock time of one forward call, measured with `time.perf_counter()` around the call only. Image loading and pre-processing are done beforehand and not timed.
- **Latency statistics:** p50, p95 and p99 (numpy linear interpolation), together with mean, standard deviation, minimum and maximum. With 100 samples, p99 rests on the slowest one or two calls, so it is reported but read with care.
- **Throughput:** images per second = batch size / median latency of a batch call.
- **Speed-up:** time with 1 thread / time with N threads, compared with the ideal speed-up N.
- **Roofline:** achieved FLOP/s = 2n³ / time for an n×n float32 matrix multiplication; achieved bandwidth = 3·4·N bytes / time for the element-wise addition of N float32 values (read 2 arrays, write 1).
- **Energy and carbon:** CodeCarbon 2.4.2 in offline mode, country Poland. This is an estimate (see the report).

## 4. System under test
- **Hardware:** MacBook Air (Apple M5: 4 super + 6 efficiency CPU cores, 153 GB/s memory bandwidth, 16 GB RAM).
- **Measurement environment:** all measurements run in the Linux ARM virtual machine on this MacBook, as in Labs 5–8: 4 vCPUs, 3.9 GB RAM. The VM does not show which physical cores its vCPUs run on, and it has no power counters.
- **Software:** Python 3.10.12, PyTorch 2.3.1, ONNX Runtime 1.18.0, NumPy 1.26.4. The exact versions are written to `results/versions.txt`.

## 5. Run rules
- **Seed:** 42 for image selection and for any random data (roofline tensors, training).
- **Warm-up:** 10 calls before timing. They are recorded separately so that the cold-start effect is visible, and they are not part of the statistics.
- **Repetitions:** 100 timed calls per session.
- **Threads:** set explicitly in every run (`torch.set_num_threads`, ORT `intra_op_num_threads`, `inter_op_num_threads = 1`). The main single-sample configuration uses 1 thread; 4 threads (all vCPUs) are reported as well.
- **Run-to-run variation:** every single-sample configuration is run in 5 independent sessions. Each session is a new Python process that loads the model again. The sessions of the configurations being compared are interleaved (A, B, A, B, …), so slow phases of the machine affect all of them.
- **Cold start:** 5 new processes, each recording the import time, the model loading time, and the first 20 calls one by one. The operating system's file cache cannot be cleared from the VM, so this is a "new process" cold start, not a cold boot.
- **Scaling experiments** (batch size, threads, roofline): 3 interleaved rounds, each with its own warm-up. The median over the rounds is reported.
- **Controlled conditions:** laptop plugged in, other applications closed, no other jobs in the VM. The VM's load average is recorded before every experiment. The power state of the Mac cannot be read from the VM, so it is confirmed by the user.

## 6. Reporting and comparison rules
- Every number is written to `results/` together with the settings that produced it. Plots are made only from these files.
- **PyTorch vs ONNX Runtime:**
  - The difference counts as real only if it is larger than the run-to-run variation, i.e. larger than the range of the 5 session medians of either runtime.
  - In addition, a bootstrap 95% confidence interval of the ratio of medians (10,000 resamples of sessions and calls) must not include 1.
  - Otherwise the result is reported as "no difference shown".
- Results from the VM are not directly comparable with native macOS; this is stated wherever absolute numbers are given.

## Deviations
(filled in after measuring; everything else was run exactly as written above)
- **Thread counts.** The list [1, 2, 4, 8, max] was used as written. The VM has 4 vCPUs, so "max" = 4 and is merged with 4, and 8 threads oversubscribe the vCPUs (2 threads per vCPU).
- **Scaling experiments** (batch size, threads) used 50 timed calls per setting and round, instead of 100, to keep each command under the VM's 3-minute limit. They have 3 rounds, so each point rests on 150 calls.
- **Training run for CodeCarbon.** It was shortened to 4 of the 10 Lab 7 epochs, for the same 3-minute limit; the energy of the full run is extrapolated linearly.
- **Cold-start import time.** For ONNX Runtime it also includes `import torch`, because the benchmark script imports torch for both runtimes. The import of `onnxruntime` itself falls into the "load model" time.
- **Power state.** The VM cannot read whether the laptop was on mains power. The user has to confirm it before the results are handed in.
