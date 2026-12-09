# Active SFT on one GPU

PIR's Active SFT (Phase I) on Qwen3.5-4B and one RTX A6000, for variant B of the reproduction in the group's `docs/split-and-compute.md`. LLaMA-Factory, which trains the code's model, pins transformers 4.55 or older, and Qwen3.5 needs transformers 5, so `train.py` runs the same training in a transformers Trainer; its docstring lists what it keeps from `LLaMA-Factory/run/PIR-7b_full_sft_4k.yaml`.

- `train.py`: the training, with one checkpoint per epoch.
- `system_prompt.txt`: the system prompt of every trace of Reasoning-While-Asking-SFT-Dataset, which the evaluation gives the trained model.

```bash
python active_sft/train.py --output_dir outputs/pir/active-sft
```

A check of 2 updates on Qwen3.5-4B took 66 s per update of 64 traces, with 36.4 GB of GPU memory at the peak; the CPU holds 67 GB for the 4.21B weights: the fp32 master weights, the 2 AdamW states, and the fp32 gradients of an update.
