# Run log — TPU v5e-1 (Part 1–2)   2026-11-05

## Environment (first cell of starter notebook)
run_id: TPU_v5_lite_20261105_155246
platform: tpu
device_kind: TPU v5 lite
n_devices: 1            (expected: Colab TPUs are single-chip)
jax: 0.11.2             (TPU image preinstalls jax/jaxlib 0.11.2 — different from the GPU image's 0.11.1; NOT upgraded)
flax: 0.12.12           (upgraded from preinstalled 0.11.2, same fix as on T4)
optax: 0.2.8
keras: 3.13.2 (JAX backend, see Problems)
numpy: 2.4.6
python: 3.13.18
colab_runtime: release-colab-external-images_20261103-060046_RC00

## Problems encountered and fixes (in addition to the flax/jax ImportError documented in run_log_T4.md,
## which happens on the TPU image too: preinstalled flax 0.11.2 + jax 0.11.2 -> same `pip install -U flax` fix)
1. Part 2 silently trained on SYNTHETIC data on the first pass: every test accuracy was ~0.10 (chance) and the
   data cell printed
     CIFAR-10 unavailable, using synthetic data: ModuleNotFoundError No module named 'tensorflow'
   Cause: the TPU runtime image has no TensorFlow, and Keras 3 defaults to the TensorFlow backend, so
   `import keras` inside load_cifar10() raised and the notebook's except-branch generated random data.
   (The T4 image has TensorFlow, so this did not happen there.)
   Fix: new cell before the data cell:
        os.environ["KERAS_BACKEND"] = "jax"      # must be set before Keras is first imported
        import keras                              # -> keras 3.13.2 backend: jax
        os.remove("results_cnn.csv")              # discard the 4 synthetic-data rows appended by the first pass
   then re-ran the data cell and everything below it (Runtime -> Run cell and below).
   Lesson for the report: a fallback that keeps the pipeline running can hide a broken dataset; always check
   DATA_SRC / test accuracy, not just that the cell finished.
   Discarded synthetic-data rows (for reference only, NOT in the CSV):
     fp32 bs= 128  compile=   4.9s  epoch=   1.55s      32280 img/s  acc=0.100
     fp32 bs= 512  compile=   4.2s  epoch=   0.54s      92337 img/s  acc=0.101
     bf16 bs= 128  compile=   4.8s  epoch=   1.55s      32286 img/s  acc=0.100
     bf16 bs= 512  compile=   5.6s  epoch=   0.45s     110095 img/s  acc=0.095
2. CIFAR-10 download from cs.toronto.edu again ~110 KB/s (~26 min). Waited.

## Part 1 — matmul (TPU v5e-1)   [10 timed iters, median; first call = compile]
without block_until_ready:    0.220 ms   (dispatch only)
with    block_until_ready:    1.055 ms   (actual work)          n=4096 fp32

n= 1024  fp32-highest   first=  1015.7 ms  median=   0.244 ms     8.81 TFLOPS    nan% of peak
n= 1024  fp32-default   first=   272.9 ms  median=   0.186 ms    11.54 TFLOPS    nan% of peak
n= 1024  bf16           first=   260.0 ms  median=   0.178 ms    12.05 TFLOPS    6.1% of peak
n= 2048  fp32-highest   first=  3655.6 ms  median=   0.798 ms    21.53 TFLOPS    nan% of peak
n= 2048  fp32-default   first=   549.6 ms  median=   0.320 ms    53.77 TFLOPS    nan% of peak
n= 2048  bf16           first=   469.5 ms  median=   0.322 ms    53.37 TFLOPS   27.1% of peak
n= 4096  fp32-highest   first=  5595.5 ms  median=   4.726 ms    29.08 TFLOPS    nan% of peak
n= 4096  fp32-default   first=   572.9 ms  median=   0.954 ms   144.13 TFLOPS    nan% of peak
n= 4096  bf16           first=   829.7 ms  median=   0.945 ms   145.41 TFLOPS   73.8% of peak
n= 8192  fp32-highest   first=  4442.0 ms  median=  35.391 ms    31.07 TFLOPS    nan% of peak
n= 8192  fp32-default   first=   455.8 ms  median=   6.994 ms   157.20 TFLOPS    nan% of peak
n= 8192  bf16           first=   529.3 ms  median=   6.145 ms   178.94 TFLOPS   90.8% of peak
(peak used by notebook: v5e bf16 197 TFLOPS; fp32 peak = None -> pct_peak NaN for fp32 modes, fill in yourself:
 v5e has no fp32 MXU path, fp32-highest is emulated with ~6 bf16 passes, which is why it is ~5-6x slower than bf16)

## Part 2 — CNN (TPU v5e-1)   [CIFAR-10 real data after the Keras-backend fix, 5 epochs, epoch time = median of epochs 2-5]
fp32 bs= 128  compile=   4.5s  epoch=   1.55s      32282 img/s  acc=0.732
fp32 bs= 512  compile=   4.1s  epoch=   0.54s      92335 img/s  acc=0.668
bf16 bs= 128  compile=   4.7s  epoch=   1.55s      32289 img/s  acc=0.739
bf16 bs= 512  compile=   5.6s  epoch=   0.45s     110066 img/s  acc=0.666
jax.devices(): [TpuDevice(id=0, process_index=0, coords=(0,0,0), core_on_chip=0)]
CU_PER_HOUR left as None (free tier shows no compute-unit rate) -> usd_per_epoch blank.
CSVs: results_matmul_TPU_v5e.csv, results_cnn_TPU_v5e.csv
