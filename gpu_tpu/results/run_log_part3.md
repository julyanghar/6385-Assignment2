# Run log — Part 3: Gemma 3 1B LoRA fine-tune (Keras 3 / JAX)   2026-11-05
Notebook: part3_gemma_lora.ipynb (Colab, Drive). Follows https://ai.google.dev/gemma/docs/lora_tuning
(preset gemma3_instruct_1b, Dolly-15k first 1000 context-free examples, LoRA rank 4, seq len 256, AdamW 5e-5, 1 epoch, batch 1, fp32).
Three prompts generated before and after (the tutorial's two + "Give me three tips for learning a new language.").

## Run 1 — Tesla T4
Environment: jax 0.11.1 (unchanged), keras 3.15.1 (upgraded from 3.13.2), keras_hub 0.33.0 (from 0.26.0), kagglehub 1.0.3,
tensorflow 2.21.0 preinstalled, python 3.13.16, colab_runtime release-colab-external-images_20261103-060046_RC00,
jax.devices(): [CudaDevice(id=0)]
Model load (from Kaggle cache):          16.0 s
Generation BEFORE (3 prompts, 256 tok):  21.0 s (first call = XLA compile), 4.3 s, 2.8 s
fit: 1000 steps, batch 1               -> epoch 349.4 s (326 ms/step), total incl. compile 350.6 s
   final loss 0.747, sparse_categorical_accuracy 0.493
Memory (jax memory_stats): peak_bytes_in_use 5.98 GB of 14.56 GB limit, 3.82 GB in use after training
Generation AFTER:                        20.5 s (compile again, since compile() was called with the sampler), 3.1 s, 0.1 s
Full outputs: part3_Tesla_T4.json
Observations for the report:
 - After tuning the style shifts toward Dolly's plain prose (no markdown headers/bold), e.g. photosynthesis answer.
 - Prompt 3 ("three tips...") returned an EMPTY response after tuning (0.1 s): the LoRA model emits end-of-sequence
   immediately. 1 epoch / rank 4 / 1000 examples is demo-scale, as the tutorial itself warns.
 - No OOM on T4 at seq_len 256, batch 1 -> no setting had to be reduced.

## Run 2 — TPU v5e-1  (2026-11-06, after the free TPU quota recovered; the 2026-11-05 attempt was refused with
   "Cannot connect to TPU backend … usage limits")
Environment: jax 0.11.2 (unchanged), keras 3.15.1 (from 3.13.2), keras_hub 0.33.0 (from 0.26.0), kagglehub 1.0.3,
python 3.13.18, colab_runtime release-colab-external-images_20261106-060046_RC00,
jax.devices(): [TpuDevice(id=0, process_index=0, coords=(0,0,0), core_on_chip=0)]
Model load (fresh runtime, re-downloaded 1.86 GB): 62.3 s   (T4 was 16 s only because its Kaggle cache was warm)
Generation BEFORE (3 prompts, 256 tok):  14.9 s (XLA compile), 1.3 s, 0.8 s
fit: 1000 steps, batch 1  ->  epoch 46.0 s (15 ms/step), total incl. compile 47.2 s
   final loss 0.746, sparse_categorical_accuracy 0.493   (identical to T4)
Memory (jax memory_stats): peak_bytes_in_use 5.98 GB of 15.75 GB limit; 3.80 GB in use after training.
   Same peak as the T4, so no sequence/batch reduction needed on either device.
Generation AFTER:  17.0 s (recompiled), 0.9 s, 0.6 s
Full outputs: part3_TPU_v5_lite.json
Training speedup TPU vs T4: 349.4 s / 46.0 s = 7.6x per epoch (15 ms vs 326 ms per step).
Note: on the TPU the 3rd prompt ("three tips...") produced a normal answer AFTER tuning (0.6 s), whereas on the T4
it returned empty. Same sampler seed; TPU vs GPU XLA numerics diverge the top-k sampling path.

## Part 1, Q3 numerical check  (added cell, run on TPU v5 lite, n = 2048; mean |element| = 36.07)
fp32-default  vs fp32-highest:  max|diff| = 0.548   rel.Frobenius = 2.4e-3
bf16          vs fp32-highest:  max|diff| = 0.899   rel.Frobenius = 2.9e-3
fp32-default  vs bf16        :  max|diff| = 0.500   rel.Frobenius = 1.7e-3
-> fp32-default and bf16 are closer to each other than to fp32-highest: both are one bf16 MXU pass (why they run at
   the same speed), while fp32-highest keeps true fp32 via several passes (why it is ~5.8x slower).

## Problems encountered and fixes
1. Model download failed:  ValueError: Preset gemma3_instruct_1b has no config.json ...  (KerasHub 0.33.0)
   Digging with kagglehub.model_download("keras/gemma3/keras/gemma3_instruct_1b/3") gave the real error:
     KaggleApiHTTPError: 403 Client Error ... ListModelInstanceVersionFiles ... make sure you are authenticated
   Checks: the license page https://www.kaggle.com/models/keras/gemma3 showed "You've consented to the license" for the
   same account as the API key (julyangphd), and the key could read public model metadata (HTTP 200).
   Cause: the stored KAGGLE_KEY is a new-style Kaggle Access Token (KGAT_...). kagglehub only sends it correctly as
   KAGGLE_API_TOKEN (bearer); KAGGLE_USERNAME + KAGGLE_KEY basic auth is for legacy kaggle.json keys.
   Colab's built-in Kaggle mount (http://172.28.0.1:8011/kagglehub/models/mount) also returned 403.
   Fix (cell 1):  os.environ["KAGGLE_API_TOKEN"] = userdata.get("KAGGLE_KEY");  os.environ["DISABLE_COLAB_CACHE"] = "1"
   -> download 1.86 GB at ~60 MB/s, 41 s.
2. New notebook had to be granted access to the Colab Secrets (dialog "Notebook does not have secret access"),
   first attempt raised TimeoutException from userdata.get.
3. pip reported "keras-nlp 0.26.0 requires keras-hub==0.26.0, but you have keras-hub 0.33.0" after the tutorial's
   `pip install -U keras-hub keras`. Harmless (keras-nlp is not used), ignored.
4. Free TPU quota exhausted -> T4 run done first (see Run 2).
