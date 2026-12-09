"""PIR's Active SFT (Phase I) on one GPU with transformers 5.

Variant B on Qwen3.5-4B: Qwen3.5 needs transformers 5, which the vendored
LLaMA-Factory refuses, and the group trains on one A6000 without DeepSpeed.

The code trains with LLaMA-Factory (LLaMA-Factory/run/PIR-7b_full_sft_4k.yaml):
DeepSeek-R1-Distill-Qwen-7B, all weights, 8 GPUs with 8 traces each, DeepSpeed
ZeRO-3 with the optimizer and the weights offloaded to the CPU. LLaMA-Factory
pins transformers 4.55 or older, which cannot load Qwen3.5, so this script
runs the same training in a plain transformers Trainer:

- data: the first --max_samples traces of the SFT dataset, each a system
  prompt, one user message, and one assistant message; the loss on the
  assistant message only (train_on_prompt false); a trace above --cutoff_len
  is cut by LLaMA-Factory's infer_seqlen;
- tokens: the 8 tags of add_tokens join the tokenizer, and the embedding grows
  only when the tokenizer outgrows it (resize_embedding_layer): Qwen3.5-4B has
  248,320 rows for 248,083 tokens, so the 6 new tags take embedding rows
  that no token of the original tokenizer used;
- loss: an update averages the token-mean losses of --groups_per_update groups
  of --traces_per_group traces, as the code averages over its 8 GPUs the loss
  that each GPU divides by its own tokens (transformers 4.51 there, where
  average_tokens_across_devices is false); each trace runs alone through the
  model, with the full logits and gradient checkpointing;
- optimizer: bf16 weights on the GPU, fp32 gradient sums on the GPU, and fp32
  master weights and AdamW on the CPU, as ZeRO-Offload; clipping at 1.0 on the
  fp32 sums; learning rate 1e-5, cosine, warm-up over 3% of the updates.

Qwen3.5's chat template puts "<think>\\n" into the generation prompt, so these
2 tokens get no loss; DeepSeek-R1's template in the code trains them.

Example: the run of the reproduction, one checkpoint per epoch
-------
python active_sft/train.py --output_dir outputs/pir/active-sft
"""
from __future__ import annotations

import argparse
import ast
import math
from typing import Any, Dict, List

import torch
import torch.nn.functional as F
from datasets import load_dataset
from transformers import (AutoModelForCausalLM, AutoTokenizer, DataCollatorForSeq2Seq, Trainer, TrainerCallback,
                          TrainingArguments)

TAGS = ["<think>", "</think>", "<asking>", "</asking>", "<response>", "</response>", "<answer>", "</answer>"]
ROLES = {"human": "user", "gpt": "assistant"}


def parse_args():
    p = argparse.ArgumentParser("PIR's Active SFT on one GPU")
    p.add_argument("--model", default="Qwen/Qwen3.5-4B")
    p.add_argument("--dataset", default="Proactive-Interactive-R1/Reasoning-While-Asking-SFT-Dataset")
    p.add_argument("--max_samples", type=int, default=4000)
    p.add_argument("--cutoff_len", type=int, default=4096)
    p.add_argument("--traces_per_group", type=int, default=8, help="the code's traces per GPU")
    p.add_argument("--groups_per_update", type=int, default=8, help="the code's GPUs")
    p.add_argument("--learning_rate", type=float, default=1e-5)
    p.add_argument("--epochs", type=float, default=3)
    p.add_argument("--warmup_ratio", type=float, default=0.03)
    p.add_argument("--max_grad_norm", type=float, default=1.0)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--save_strategy", default="epoch", help="epoch saves the 3 checkpoints that validation compares")
    p.add_argument("--max_steps", type=int, default=-1, help="stop after this many updates, for a smoke test")
    p.add_argument("--output_dir", required=True)
    return p.parse_args()


# --------------------------------------------------------------------------- #
# Data                                                                        #
# --------------------------------------------------------------------------- #
def infer_seqlen(source_len: int, target_len: int, cutoff_len: int):
    """LLaMA-Factory's truncation (src/llamafactory/data/processor/processor_utils.py)."""
    if target_len * 2 < cutoff_len:
        max_target_len = cutoff_len
    elif source_len * 2 < cutoff_len:
        max_target_len = cutoff_len - source_len
    else:
        max_target_len = int(cutoff_len * (target_len / (source_len + target_len)))
    new_target_len = min(max_target_len, target_len)
    new_source_len = min(max(cutoff_len - new_target_len, 0), source_len)
    return new_source_len, new_target_len


def token_ids(out) -> List[int]:
    return list(out["input_ids"] if hasattr(out, "keys") else out)


def encode(row: Dict[str, Any], tok, cutoff_len: int) -> Dict[str, List[int]]:
    """input_ids and labels of one trace: the system prompt and the user message without loss, the assistant message
    with it."""
    conv = ast.literal_eval(row["conversations"]) if isinstance(row["conversations"], str) else row["conversations"]
    msgs = [{"role": "system", "content": row["system"]}]
    msgs += [{"role": ROLES[m["from"]], "content": m["value"]} for m in conv]
    if [m["role"] for m in msgs] != ["system", "user", "assistant"]:
        raise ValueError(f"expected one user and one assistant message, got {[m['role'] for m in msgs]}")
    prompt = token_ids(tok.apply_chat_template(msgs[:-1], add_generation_prompt=True, tokenize=True,
                                               enable_thinking=True))
    full = token_ids(tok.apply_chat_template(msgs, tokenize=True, enable_thinking=True))
    if full[:len(prompt)] != prompt:
        raise ValueError("the chat template does not render the prompt as a prefix of the trace")
    target = full[len(prompt):]
    s, t = infer_seqlen(len(prompt), len(target), cutoff_len)
    return {"input_ids": prompt[:s] + target[:t], "attention_mask": [1] * (s + t), "labels": [-100] * s + target[:t]}


def add_tags(model, tok) -> int:
    """LLaMA-Factory's add_tokens with resize_vocab: new rows, at a noisy mean of the old ones, only when needed."""
    added = tok.add_tokens(TAGS, special_tokens=False)
    rows = model.get_input_embeddings().weight.shape[0]
    if len(tok) > rows:
        model.resize_token_embeddings(len(tok), pad_to_multiple_of=64)
        new = model.get_input_embeddings().weight.shape[0] - rows
        for w in {model.get_input_embeddings().weight, model.get_output_embeddings().weight}:
            with torch.no_grad():
                noise = torch.randn_like(w[-new:]) / math.sqrt(w.shape[1])
                w[-new:] = w[:-new].mean(dim=0, keepdim=True) + noise
        model.config.vocab_size = rows + new
    return added


# --------------------------------------------------------------------------- #
# Optimizer                                                                   #
# --------------------------------------------------------------------------- #
# Variant B on Qwen3.5-4B: the fp32 master weights and the 2 AdamW states of the 4.21B weights take 50 GB, more than
# the 48 GB of the A6000; the code offloads them to the CPU with DeepSpeed, which the group's environment lacks, and the
# time estimate of the group's docs/split-and-compute.md counts this offload at 4.7 s per update.
class OffloadedAdamW(torch.optim.AdamW):
    """AdamW on fp32 master weights in CPU memory for the bf16 weights on the GPU, as ZeRO-Offload. Each backward pass
    adds the bf16 gradient of a weight to its fp32 sum on the GPU and frees it; step() clips the sums by their global
    norm, moves them to the CPU, updates the masters, and copies them into the bf16 weights."""

    def __init__(self, params, max_grad_norm: float, **adamw_kwargs):
        self.gpu_params = [p for p in params if p.requires_grad]
        masters = [p.detach().to("cpu", torch.float32).pin_memory() for p in self.gpu_params]
        self.cpu_grads = [torch.empty_like(m).pin_memory() for m in masters]
        self.sums = [torch.zeros_like(p, dtype=torch.float32) for p in self.gpu_params]
        self.max_grad_norm = max_grad_norm
        self.last_grad_norm = None
        for p, s in zip(self.gpu_params, self.sums):
            p.register_post_accumulate_grad_hook(self._accumulate(s))
        try:
            super().__init__(masters, fused=True, **adamw_kwargs)
        except RuntimeError:
            super().__init__(masters, foreach=True, **adamw_kwargs)

    @staticmethod
    def _accumulate(s: torch.Tensor):
        def hook(p: torch.Tensor):
            s.add_(p.grad)
            p.grad = None
        return hook

    @torch.no_grad()
    def step(self, closure=None):
        norm = torch.linalg.vector_norm(torch.stack([torch.linalg.vector_norm(s) for s in self.sums]))
        self.last_grad_norm = norm.item()
        coef = min(1.0, self.max_grad_norm / (self.last_grad_norm + 1e-6)) if self.max_grad_norm > 0 else 1.0
        masters = [m for g in self.param_groups for m in g["params"]]
        for m, g, s in zip(masters, self.cpu_grads, self.sums):
            g.copy_(s.mul_(coef), non_blocking=True)
            m.grad = g
        torch.cuda.synchronize()
        super().step(closure)
        for p, m, s in zip(self.gpu_params, masters, self.sums):
            p.copy_(m, non_blocking=True)
            s.zero_()
        torch.cuda.synchronize()


class GradNormToLog(TrainerCallback):
    """Logs the norm of the fp32 gradient sums before clipping, which the Trainer cannot see."""

    def on_log(self, args, state, control, logs=None, optimizer=None, **kwargs):
        opt = getattr(optimizer, "optimizer", optimizer)
        if logs is not None and getattr(opt, "last_grad_norm", None) is not None:
            logs["grad_norm"] = opt.last_grad_norm


# --------------------------------------------------------------------------- #
# Trainer                                                                     #
# --------------------------------------------------------------------------- #
# Variant B on Qwen3.5-4B: on one GPU in place of the code's 8, each micro-batch of 8 traces stands for one GPU's batch,
# which keeps the code's loss, and each trace runs alone through the model, as the time estimate counts.
class GroupMeanTrainer(Trainer):
    """A micro-batch of the dataloader is one group of traces. Each trace runs alone through the model, with its loss
    summed over its assistant tokens and divided by the tokens of its group and by the groups of the update."""

    def __init__(self, *args, max_grad_norm: float, **kwargs):
        super().__init__(*args, **kwargs)
        self.offload_max_grad_norm = max_grad_norm

    def create_optimizer(self, model=None):
        if self.optimizer is None:
            self.optimizer = OffloadedAdamW(
                list((model or self.model).parameters()), max_grad_norm=self.offload_max_grad_norm,
                lr=self.args.learning_rate, betas=(self.args.adam_beta1, self.args.adam_beta2),
                eps=self.args.adam_epsilon, weight_decay=self.args.weight_decay)
        return self.optimizer

    def training_step(self, model, inputs, num_items_in_batch=None):
        model.train()
        inputs = self._prepare_inputs(inputs)
        group_tokens = (inputs["labels"][:, 1:] != -100).sum().item()
        groups = getattr(self, "current_gradient_accumulation_steps", self.args.gradient_accumulation_steps)
        total = torch.zeros((), device=inputs["input_ids"].device)
        for j in range(inputs["input_ids"].shape[0]):
            n = int(inputs["attention_mask"][j].sum())
            ids, labels = inputs["input_ids"][j:j + 1, :n], inputs["labels"][j, 1:n]
            with self.compute_loss_context_manager():
                logits = model(input_ids=ids, use_cache=False).logits[0, :-1].float()
                loss = F.cross_entropy(logits, labels, ignore_index=-100, reduction="sum") / (group_tokens * groups)
            self.accelerator.backward(loss)
            total += loss.detach()
            del logits, loss
        return total


def main():
    args = parse_args()
    tok = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.bfloat16, device_map={"": 0})
    added = add_tags(model, tok)
    print(f"added {added} tags; tokenizer {len(tok)}, embedding rows {model.get_input_embeddings().weight.shape[0]}")

    rows = load_dataset(args.dataset, split="train")
    rows = rows.select(range(min(args.max_samples, len(rows))))
    data = rows.map(lambda r: encode(r, tok, args.cutoff_len), remove_columns=rows.column_names)
    print(f"{len(data)} traces, {sum(map(len, data['input_ids'])):,} tokens")

    targs = TrainingArguments(
        output_dir=args.output_dir,
        per_device_train_batch_size=args.traces_per_group,
        gradient_accumulation_steps=args.groups_per_update,
        num_train_epochs=args.epochs,
        max_steps=args.max_steps,
        learning_rate=args.learning_rate,
        lr_scheduler_type="cosine",
        warmup_steps=args.warmup_ratio,
        weight_decay=0.0,
        max_grad_norm=0.0,  # OffloadedAdamW clips the fp32 sums
        bf16=True,
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        logging_steps=1,
        save_strategy=args.save_strategy,
        save_only_model=True,
        seed=args.seed,
        remove_unused_columns=False,
        report_to="none",
    )
    trainer = GroupMeanTrainer(
        model=model,
        args=targs,
        train_dataset=data,
        data_collator=DataCollatorForSeq2Seq(tok, label_pad_token_id=-100),
        processing_class=tok,
        callbacks=[GradNormToLog()],
        max_grad_norm=args.max_grad_norm,
    )
    trainer.train()


if __name__ == "__main__":
    main()
