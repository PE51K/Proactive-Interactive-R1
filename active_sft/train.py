"""PIR's Active SFT (Phase I) on Qwen3.5-4B with LoRA on one GPU.

docs/reproduction.md (envsynth-interactive-agents, experiments/clarification/underspecified-multi-turn-task), PIR:
Active SFT. The code trains with LLaMA-Factory (LLaMA-Factory/run/PIR-7b_full_sft_4k.yaml), which pins transformers
4.55 or older and has no Qwen3.5 template; training_framework, to_be: "PIR's data handling and loss normalization
ported to TRL's SFT trainer, or to a plain loop on transformers 5.22.2 and PEFT 0.22.0". This script is the plain
loop on transformers' Trainer:

- base_model, to_be: "Qwen3.5-4B in bf16, with its template and thinking on"; the traces render with Qwen3.5's
  template and enable_thinking, whose generation prompt ends with "<think>\\n";
- trainable_part, to_be: "CollabLLM's LoRA configuration, plus the embedding rows of the 6 tags Qwen3.5-4B lacks
  (<asking>, </asking>, <response>, </response>, <answer>, </answer>) via PEFT's trainable_token_indices";
  add_tokens of the yaml adds the 8 tags to the tokenizer, and resize_vocab grows the embedding only when the
  tokenizer outgrows it (LLaMA-Factory's resize_embedding_layer): Qwen3.5-4B has 248,320 rows for 248,077 tokens, so
  the 6 new tags take rows that no token used. Those rows hold one value in Qwen3.5-4B (largest difference 0.00012),
  and with tied embeddings a tag's row both reads and writes it, so the 6 tags started equal and stayed at a cosine
  of 0.994 to 0.999 after 375 updates at 1e-5: the trained model wrote </asking> where <asking> belongs.
  --tag_init subword_mean starts each tag's row at the mean of the rows of its sub-words (for <asking>: "<",
  "asking", ">"); --tag_init loaded keeps the rows as loaded, as the code does. With tied embeddings, PEFT ties
  the lm_head's token adapter to the embedding's;
- training_data, to_be: "Unchanged": the first --max_samples (max_samples: 4000) traces of
  Reasoning-While-Asking-SFT-Dataset, loss on the assistant message only (train_on_prompt false), a trace above
  --cutoff_len (cutoff_len: 4096) cut by LLaMA-Factory's infer_seqlen;
- training_recipe, to_be: "Unchanged; the code's values": 3 epochs, learning rate 1e-5, cosine, warm-up ratio 0.03,
  weight decay 0, clipping at 1.0 (transformers' default), 32 traces per update;
- hardware_and_step_layout, to_be: "One A6000, one trace per micro-batch, 32 accumulation steps, full logits with
  gradient checkpointing"; the loss keeps the code's normalization: each of the code's 4 GPUs divides the summed
  loss of its 8 traces by their assistant tokens (transformers 4.51 there, average_tokens_across_devices false), and
  DDP averages the 4 GPUs, so an update averages the token-mean losses of --groups_per_update groups of
  --traces_per_group traces;
- trace_logging, to_be: "Training: loss, learning rate and gradient norm per step to a local JSONL" (train_log.jsonl).

Example: the run of the reproduction, one checkpoint per epoch
-------
python active_sft/train.py --model $MODELS/Qwen3.5-4B-text --output_dir outputs/pir/active-sft
"""
from __future__ import annotations

import argparse
import ast
import json
import math
import os
import time
from typing import Any, Dict, List

import torch
import torch.nn.functional as F
from datasets import load_dataset
from peft import LoraConfig, get_peft_model
from transformers import (AutoModelForCausalLM, AutoTokenizer, DataCollatorForSeq2Seq, Trainer, TrainerCallback,
                          TrainingArguments)

TAGS = ["<think>", "</think>", "<asking>", "</asking>", "<response>", "</response>", "<answer>", "</answer>"]
ROLES = {"human": "user", "gpt": "assistant"}


def parse_args():
    p = argparse.ArgumentParser("PIR's Active SFT on one GPU")
    p.add_argument("--model", required=True, help="Qwen3.5-4B's language model (Qwen3_5ForCausalLM)")
    p.add_argument("--dataset", default="Proactive-Interactive-R1/Reasoning-While-Asking-SFT-Dataset")
    p.add_argument("--max_samples", type=int, default=4000)
    p.add_argument("--cutoff_len", type=int, default=4096)
    p.add_argument("--traces_per_group", type=int, default=8, help="the code's traces per GPU")
    p.add_argument("--groups_per_update", type=int, default=4, help="the code's GPUs")
    p.add_argument("--learning_rate", type=float, default=1e-5)
    p.add_argument("--epochs", type=float, default=3)
    p.add_argument("--warmup_ratio", type=float, default=0.03)
    p.add_argument("--max_grad_norm", type=float, default=1.0)
    p.add_argument("--seed", type=int, default=42)
    # docs/reproduction.md, PIR: Active SFT, trainable_part, to_be: CollabLLM's LoRA configuration, the defaults of
    # CollabLLM's scripts/train/sft.py.
    p.add_argument("--peft_r", type=int, default=32)
    p.add_argument("--peft_alpha", type=int, default=16)
    p.add_argument("--target_modules", default="q_proj,k_proj,v_proj,o_proj,gate_proj,up_proj,down_proj")
    p.add_argument("--tag_init", choices=["subword_mean", "loaded"], default="subword_mean",
                   help="the starting rows of the new tags: the mean of their sub-words' rows, or the rows as loaded")
    p.add_argument("--save_strategy", default="epoch", help="epoch saves one checkpoint per epoch")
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


def add_tags(model, tok, tag_init: str = "subword_mean") -> List[int]:
    """LLaMA-Factory's add_tokens with resize_vocab; returns the ids of the tags that the tokenizer lacked."""
    known = set(tok.get_vocab())
    new_tags = [t for t in TAGS if t not in known]
    # the sub-words of each new tag under the tokenizer as loaded, before the tag becomes one token
    pieces = {t: tok(t, add_special_tokens=False)["input_ids"] for t in new_tags}
    tok.add_tokens(TAGS, special_tokens=False)
    new_ids = [tok.convert_tokens_to_ids(t) for t in new_tags]
    rows = model.get_input_embeddings().weight.shape[0]
    if len(tok) > rows:
        # resize_embedding_layer: new rows at a noisy mean of the old ones
        model.resize_token_embeddings(len(tok), pad_to_multiple_of=64)
        new = model.get_input_embeddings().weight.shape[0] - rows
        for w in {model.get_input_embeddings().weight, model.get_output_embeddings().weight}:
            with torch.no_grad():
                noise = torch.randn_like(w[-new:]) / math.sqrt(w.shape[1])
                w[-new:] = w[:-new].mean(dim=0, keepdim=True) + noise
    elif tag_init == "subword_mean":
        # PEFT's trainable_token_indices copies these rows as the starting values of the trained ones
        weights = {w.data_ptr(): w for w in (model.get_input_embeddings().weight, model.get_output_embeddings().weight)}
        for w in weights.values():
            with torch.no_grad():
                for t, i in zip(new_tags, new_ids):
                    w[i] = w[pieces[t]].float().mean(dim=0).to(w.dtype)
        print("tag sub-words: " + "; ".join(f"{t} = {tok.convert_ids_to_tokens(pieces[t])}" for t in new_tags))
    return new_ids


def tag_row_report(rows: torch.Tensor) -> Dict[str, Any]:
    """The norms of the tags' rows and the cosine between each pair; rows at a cosine near 1 give their tags
    near-equal logits."""
    rows = rows.detach().float().cpu()
    unit = F.normalize(rows, dim=1)
    cos = unit @ unit.T
    off = cos[~torch.eye(len(rows), dtype=torch.bool)]
    return {"norms": [round(v, 4) for v in rows.norm(dim=1).tolist()],
            "cosine_min": round(off.min().item(), 4), "cosine_max": round(off.max().item(), 4)}


# --------------------------------------------------------------------------- #
# Trainer                                                                     #
# --------------------------------------------------------------------------- #
class GroupMeanTrainer(Trainer):
    """A micro-batch of the dataloader is one group of traces. Each trace runs alone through the model, with its loss
    summed over its assistant tokens and divided by the tokens of its group and by the groups of the update."""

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


class JsonlLog(TrainerCallback):
    """docs/reproduction.md, PIR: Active SFT, trace_logging: one line per logged step."""

    def __init__(self, path: str):
        self.path = path

    def on_log(self, args, state, control, logs=None, **kwargs):
        if state.is_world_process_zero and logs:
            with open(self.path, "a") as f:
                f.write(json.dumps({"step": state.global_step, "epoch": state.epoch, "time": time.time(), **logs})
                        + "\n")


def main():
    args = parse_args()
    os.makedirs(args.output_dir, exist_ok=True)
    tok = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.bfloat16, device_map={"": 0})
    new_ids = add_tags(model, tok, args.tag_init)
    print(f"new tag ids {new_ids}; tokenizer {len(tok)}, embedding rows {model.get_input_embeddings().weight.shape[0]}")
    tag_rows = {"tag_init": args.tag_init, "tag_ids": new_ids,
                "start": tag_row_report(model.get_input_embeddings().weight[new_ids])}
    print(f"tag rows at the start: {tag_rows['start']}")

    lora_cfg = LoraConfig(
        r=args.peft_r,
        lora_alpha=args.peft_alpha,
        bias="none",
        task_type="CAUSAL_LM",
        init_lora_weights="gaussian",
        target_modules=args.target_modules.split(","),
        trainable_token_indices={"embed_tokens": new_ids},
    )
    model = get_peft_model(model, lora_cfg)
    # With tied embeddings the tags' output rows must train with their input rows, as in the code's full fine-tuning.
    wrapped = [n for n, m in model.named_modules() if type(m).__name__ == "TrainableTokensWrapper"]
    if model.config.tie_word_embeddings and not any(n.endswith("lm_head") for n in wrapped):
        raise RuntimeError(f"tied embeddings, but only {wrapped} carry the tags' rows")
    print(f"trainable token wrappers: {wrapped}")
    model.print_trainable_parameters()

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
        # transformers 5.22 takes the warm-up ratio as a float warmup_steps
        warmup_steps=args.warmup_ratio,
        weight_decay=0.0,
        max_grad_norm=args.max_grad_norm,
        optim="adamw_torch",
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
        callbacks=[JsonlLog(os.path.join(args.output_dir, "train_log.jsonl"))],
    )
    trainer.train()
    trained = [p for n, p in model.named_parameters() if "trainable_tokens_delta" in n]
    if len(trained) == 1:
        tag_rows["end"] = tag_row_report(trained[0])
        print(f"tag rows at the end: {tag_rows['end']}")
    with open(os.path.join(args.output_dir, "tag_rows.json"), "w") as f:
        json.dump(tag_rows, f, indent=2)
    if args.save_strategy == "no" or args.max_steps > 0:
        trainer.save_model(os.path.join(args.output_dir, f"checkpoint-{trainer.state.global_step}"))


if __name__ == "__main__":
    main()
