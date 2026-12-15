# Active SFT on Qwen3.5-4B

PIR's Active SFT (Phase I) and its Abg-CoQA generation on Qwen3.5-4B and one RTX A6000, for the reproduction in variant B of envsynth-interactive-agents (`experiments/clarification/underspecified-multi-turn-task/docs/reproduction.md`, section "PIR: Active SFT"). LLaMA-Factory, which trains the code's model, pins transformers 4.55 or older and has no Qwen3.5 template, so `train.py` runs the training of `LLaMA-Factory/run/PIR-7b_full_sft_4k.yaml` in a transformers Trainer, with CollabLLM's LoRA configuration and the rows of the 6 new tags trainable.

- `train.py`: the training, one checkpoint per epoch, and `train_log.jsonl` with the loss, learning rate, and gradient norm of each update.
- `merge.py`: a checkpoint's adapter and tag rows merged in fp32 into bf16 weights, with the tokenizer, for vLLM.
- `abg_coqa_generate.py`: `generalization_eval/abg_coqa/run_coqa_direct_generation.py` on offline vLLM, one JSONL line per question; CollabLLM's `scripts/engine/eval_abg_coqa.py --responses` labels the responses.

The evaluation on the 3 chat benchmarks runs PIR's asking loop inside CollabLLM's harness (`collabllm/pir_loop.py` of PE51K/collabllm, branch `clarif/umtt/reproduction-variant-b`), which reads PIR's user simulator and helpfulness prompts from this repository.

```bash
python active_sft/train.py --model <Qwen3.5-4B language model> --output_dir outputs/pir/active-sft
python active_sft/merge.py --checkpoint outputs/pir/active-sft/checkpoint-125 --output outputs/pir/merged/checkpoint-125
python active_sft/abg_coqa_generate.py --model outputs/pir/merged/checkpoint-125 --data_file coqa_abg_test.json \
    --output outputs/pir/abg-coqa/responses.jsonl
```
