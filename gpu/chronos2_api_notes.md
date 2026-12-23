# Chronos-2 API notes (chronos-forecasting 3.0.0, checked 2026-12-08)

Checked by reading the installed package source (`chronos/chronos2/pipeline.py`, `model.py`, `trainer.py`, `df_utils.py`).
Model: `amazon/chronos-2` (120M class). `from chronos import Chronos2Pipeline` still works in 3.0.0 (the package also ships a separate `chronos3` module).

## Environment on this machine
- GPU: **Intel Arc integrated graphics** (Core Ultra 7 155H, 32 GB shared RAM). No NVIDIA GPU, so no CUDA.
- PyTorch 2.15.0+xpu (Intel XPU build from download.pytorch.org/whl/xpu); `torch.xpu.is_available() == True`.
- venv: `C:\Users\<user>\venvs\chronos2` (kept outside Google Drive so ~3 GB of packages are not synced).
  Run with `C:\Users\<user>\venvs\chronos2\Scripts\python.exe`.
- Other versions: transformers 5.26.0, pandas 3.1.2. `peft` is NOT installed (needed only for LoRA).

## predict_df
```
predict_df(df, future_df=None, id_column="item_id", timestamp_column="timestamp",
           target="target" | [..], prediction_length=None,
           quantile_levels=[0.1..0.9], batch_size=256, context_length=None,
           cross_learning=False, validate_inputs=True, freq=None, **predict_kwargs)
```
- Columns in `df` other than id/timestamp/target = past covariates; those also in `future_df` = known future covariates.
- `future_df` must contain exactly the same ids as `df` and exactly `prediction_length` rows per id, no target column.
- Timestamps must be regular with no gaps (future timestamps are generated from the inferred frequency). NaN targets are allowed (treated as missing).
- Output columns: `<id_column>`, `<timestamp_column>` (names kept as passed, here `series`, `dt`), `target_name`,
  `predictions` (= median), and one column per quantile level named `str(q)`, e.g. `"0.8"`, `"0.9"`, `"0.95"`.
- Model's native quantile grid: 0.01, 0.05, 0.1, 0.15, ..., 0.95, 0.99 (other levels are interpolated).
- Default model context length 8192 (input patch 16, output patch 16).

## Fine-tuning: `Chronos2Pipeline.fit(...)` exists
```
fit(inputs, prediction_length, validation_inputs=None,
    finetune_mode="full" | "lora", lora_config=None (LoraConfig or dict),
    context_length=None, learning_rate=1e-6, num_steps=1000, batch_size=256,
    output_dir=None, min_past=None, finetuned_ckpt_name="finetuned-ckpt",
    callbacks=None, remove_printer_callback=False, disable_data_parallel=True,
    **extra_trainer_kwargs)  -> new Chronos2Pipeline (original untouched; checkpoint saved)
```
- `inputs`: same formats as `predict()` (list of dicts with target / past_covariates / future_covariates), or
  build from a long DataFrame with `chronos.chronos2.preprocess.from_data_frame`.
- **LoRA: supported** (`finetune_mode="lora"`, requires `pip install peft`). Default LoRA config: r=8, alpha=16 on
  self-attention q/k/v/o and `output_patch_embedding.output_layer`. Recommended LR for LoRA ~1e-5.
- Uses a HuggingFace `Trainer` subclass (`Chronos2Trainer`); `extra_trainer_kwargs` go to `TrainingArguments`.
  Validation (`validation_inputs`) turns on eval/save every 100 steps and keeps the best model.
- bf16/tf32 are only switched on automatically for CUDA sm80+; on XPU it trains in fp32 unless passed via kwargs.
- **Custom loss: no argument for it.** The loss is hard-coded in `Chronos2Model._compute_loss`: pinball (quantile)
  loss over the model's 21 quantile levels on instance-normalised targets, masked for missing targets
  (`future_target_mask`) and known-covariate positions, mean over horizon, sum over quantiles, mean over batch.
  Options for a custom loss: (a) supply a `future_target_mask` per step (dataset path) to drop censored
  observations from the loss; (b) subclass `Chronos2Model` and override `_compute_loss` (e.g. a censored/
  Tobit-style pinball loss), or subclass `Chronos2Trainer` and override `compute_loss`, then replicate the short
  body of `fit()`. Both are small, but outside the public API, so pin the package version if used.

## Speed on this machine (2,000 series, 1-step forecast, 5 known covariates)
| setting | seconds per forecast day |
|---|---|
| XPU, ctx 512, fp32, batch 256 | ~55 (80 s/day in the real script incl. pandas prep) |
| XPU, ctx 256, fp32, batch 256 | ~31 |
| XPU, ctx 256, bf16, batch 64 | ~26 |
| CPU, ctx 512, fp32 | ~354 |
The full run uses ctx 256, fp32.
