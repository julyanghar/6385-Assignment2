# Run log — T4 (Part 1–2)   2026-11-05

## Environment (first cell of starter notebook)
run_id: Tesla_T4_20261105_152101
platform: gpu
device_kind: Tesla T4
n_devices: 1
jax: 0.11.1
flax: 0.12.12   (upgraded from Colab-preinstalled 0.11.2, see Problems)
optax: 0.2.8
keras: 3.13.2
numpy: 2.4.6
python: 3.13.16
colab_runtime: release-colab-external-images_20261103-060046_RC00
jax.devices(): [CudaDevice(id=0)]  (device_kind 'Tesla T4')

## Problems encountered and fixes
1. `from flax import nnx` failed on the unmodified notebook:
   ImportError: cannot import name 'mutable_array' from 'jax._src.core'
     (/usr/local/lib/python3.13/dist-packages/jax/_src/core.py)
   raised in flax/nnx/variablelib.py line 52:
     from jax._src.core import mutable_array, MutableArray
   Cause: Colab preinstalls flax 0.11.2 together with jax 0.11.1; jax 0.11.1 renamed the
   mutable-array API (now jax.new_ref / jax.Ref / jax.ArrayRef), flax 0.11.2 still imports the old name.
   Fix: upgrade flax ONLY (jax untouched, as the assignment requires on TPU):
        !pip install -q -U flax       -> flax 0.12.12, jax/jaxlib stay 0.11.1
   (pip --dry-run confirmed no jax change: "Would install flax-0.12.12")
   Added as a new cell right after the first (install-if-missing) cell.

2. After the pip upgrade, re-running the cell gave a second ImportError:
   ImportError: cannot import name 'BasicConfigContext' from 'flax.typing'
   Cause: the old flax 0.11.2 modules were already imported into the running kernel.
   Fix: Runtime -> Restart session and run all.

3. CIFAR-10 download (keras.datasets.cifar10 from cs.toronto.edu, 170 MB) was slow (~110 KB/s, ~20 min).
   No change made; waited.

## Part 1 — matmul (T4)   [notebook output, 10 timed iters, median; first call = compile]
without block_until_ready:  0.733 ms (dispatch only)
with    block_until_ready: 33.436 ms (actual work)        n=4096 fp32

n= 1024 fp32-highest first=   65.1 ms  median=   0.541 ms   3.97 TFLOPS  49.0% of peak
n= 1024 fp32-default first=   69.3 ms  median=   1.982 ms   1.08 TFLOPS  13.4% of peak
n= 1024 bf16         first=  130.6 ms  median=   0.917 ms   2.34 TFLOPS   3.6% of peak
n= 2048 fp32-highest first=  233.0 ms  median=   6.492 ms   2.65 TFLOPS  32.7% of peak
n= 2048 fp32-default first=  149.8 ms  median=   5.783 ms   2.97 TFLOPS  36.7% of peak
n= 2048 bf16         first=  115.2 ms  median=   3.223 ms   5.33 TFLOPS   8.2% of peak
n= 4096 fp32-highest first=  248.7 ms  median=  33.953 ms   4.05 TFLOPS  50.0% of peak
n= 4096 fp32-default first=   92.1 ms  median=  32.024 ms   4.29 TFLOPS  53.0% of peak
n= 4096 bf16         first=  229.8 ms  median=  30.661 ms   4.48 TFLOPS   6.9% of peak
n= 8192 fp32-highest first= 2042.0 ms  median= 242.422 ms   4.54 TFLOPS  56.0% of peak
n= 8192 fp32-default first= 1947.0 ms  median= 237.211 ms   4.64 TFLOPS  57.2% of peak
n= 8192 bf16         first=  292.1 ms  median= 248.521 ms   4.42 TFLOPS   6.8% of peak
(peak used by notebook: T4 bf16/fp16 tensor 65.0 TFLOPS, fp32 8.1 TFLOPS)

## Part 2 — CNN (T4)   [CIFAR-10 real data, 5 epochs, epoch time = median of epochs 2-5]
fp32 bs= 128  compile=   4.1s  epoch=   1.31s      38058 img/s  acc=0.741
fp32 bs= 512  compile=   4.1s  epoch=   1.30s      38347 img/s  acc=0.659
bf16 bs= 128  compile=   2.5s  epoch=   1.32s      37931 img/s  acc=0.738
bf16 bs= 512  compile=   2.8s  epoch=   1.33s      37266 img/s  acc=0.659
CU_PER_HOUR left as None (free tier shows no compute-unit rate) -> usd_per_epoch blank.
CSVs: results_matmul_T4.csv, results_cnn_T4.csv (same columns as the notebook's files).
