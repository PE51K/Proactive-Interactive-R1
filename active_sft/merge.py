"""Merge a checkpoint of train.py into the weights that vLLM loads.

docs/reproduction.md (envsynth-interactive-agents, experiments/clarification/underspecified-multi-turn-task), PIR:
Active SFT, inference_engine, to_be: "Variant B: memory share 0.85, CUDA graphs. The adapter and the 6 new embedding
rows are merged into the weights that vLLM loads". The merge runs in fp32 on the CPU and saves bf16 weights with the
tokenizer that holds the tags.

python active_sft/merge.py --checkpoint outputs/pir/active-sft/checkpoint-125 --output outputs/pir/merged/epoch-1
"""
from __future__ import annotations

import argparse
import json
import os

import torch
from peft import PeftConfig, PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer


def save_staged(model, tok, output: str) -> None:
    """fixes: save_pretrained writes safetensors to the cluster's NFS at about 4 MB/s (8.4 GB of Qwen3.5-4B in 34
    minutes), while sequential writes reach 33 MB/s. The model is saved to the node's local disk, then copied."""
    import shutil
    import tempfile
    stage = tempfile.mkdtemp(prefix="save-staged-")
    try:
        model.save_pretrained(stage, safe_serialization=True)
        tok.save_pretrained(stage)
        os.makedirs(output, exist_ok=True)
        for name in os.listdir(stage):
            shutil.copyfile(os.path.join(stage, name), os.path.join(output, name))
    finally:
        shutil.rmtree(stage, ignore_errors=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--output", required=True)
    args = p.parse_args()

    base_path = PeftConfig.from_pretrained(args.checkpoint).base_model_name_or_path
    tok = AutoTokenizer.from_pretrained(args.checkpoint)
    base = AutoModelForCausalLM.from_pretrained(base_path, dtype=torch.float32, device_map={"": "cpu"})
    rows = base.get_input_embeddings().weight.shape[0]
    if len(tok) > rows:
        raise ValueError(f"tokenizer {len(tok)} > embedding rows {rows}: train.py resized the embedding")
    tags = ["<asking>", "</asking>", "<response>", "</response>", "<answer>", "</answer>"]
    ids = tok.convert_tokens_to_ids(tags)
    before = base.get_input_embeddings().weight[ids].clone()

    merged = PeftModel.from_pretrained(base, args.checkpoint).merge_and_unload()
    after_in = merged.get_input_embeddings().weight[ids]
    after_out = merged.get_output_embeddings().weight[ids]
    report = {
        "checkpoint": args.checkpoint,
        "base": base_path,
        "tag_ids": ids,
        "tag_rows_changed": float((after_in - before).abs().max()),
        "tied": merged.get_input_embeddings().weight.data_ptr() == merged.get_output_embeddings().weight.data_ptr(),
        "output_rows_equal_input_rows": bool(torch.equal(after_in, after_out)),
    }
    print(json.dumps(report, indent=2))
    if not report["output_rows_equal_input_rows"]:
        raise RuntimeError("the merged output rows of the tags differ from their input rows")

    save_staged(merged.to(torch.bfloat16), tok, args.output)
    with open(os.path.join(args.output, "merge_report.json"), "w") as f:
        json.dump(report, f, indent=2)


if __name__ == "__main__":
    main()
