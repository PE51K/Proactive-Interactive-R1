"""PIR's Abg-CoQA generation (generalization_eval/abg_coqa/run_coqa_direct_generation.py) on offline vLLM.

docs/reproduction.md (envsynth-interactive-agents, experiments/clarification/underspecified-multi-turn-task), PIR:
Active SFT, abg_coqa, to_be: "Same input and decoding on all 1,055 test questions, with the SFT model. Responses
labeled by branch review's judge (eval_single_turn.py, maybe-ambiguous-qa.txt) on DeepSeek"; the labels come from
CollabLLM's scripts/engine/eval_abg_coqa.py --responses on this script's JSONL.

Kept from the code: the system prompt with <answer>, the user message, T 0.6 and top-p 0.95 (ModelClient), a
4,096-token context of which the prompt's tokens are subtracted for max_tokens, the completion starting with
"<think>\\n", and the response as the text after the last </think>. The code sends [system, user] with
continue_final_message, which on Qwen3.5's template continues the user's message; here the prompt is the template's
generation prompt with thinking on, which ends with "<think>\\n". trace_logging, to_be: "Abg-CoQA: one line per
question, written as it ends": lines go out after each chunk of --chunk questions, and a rerun skips written ones.

--stop_at_asking is the stop of the code's second script, run_coqa_interactive_generation.py (stop_tokens
"</asking>"; its main call is commented out): the generation ends at </asking>, and the response that the judge
labels is then the question inside the last <asking>...</asking>, as an asking round is an assistant question in the
chat benchmarks. Without it, the model writes the reply to its own question and goes on, and the judge reads only the
text after </think>: in the first run it labeled 5 of the 44 ambiguous questions with an asking tag as asked. A stop
at </asking> with no <asking> before it leaves the text after </think> as the response and is counted as stray_stop.

python active_sft/abg_coqa_generate.py --model outputs/pir/merged/epoch-2 \\
    --data_file coqa_abg_test.json --output outputs/pir/abg-coqa/responses.jsonl
"""
from __future__ import annotations

import argparse
import json
import os
import re

SYSTEM_PROMPT = (
    "Answer the given question. "
    "You must conduct reasoning inside <think> and </think> first every time you get new information. "
    "If you find you lack some knowledge or clarification is required, you can call a asking engine by <asking> query </asking> and it will return the requested information between <response> and </response>. "
    "You can ask as many times as your want. "
    "If you find no further external knowledge needed, you can directly provide the answer inside <answer> and </answer>, without detailed illustrations."
)
MAX_MODEL_LEN = 4096


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True, help="the merged model of merge.py")
    p.add_argument("--data_file", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--temperature", type=float, default=0.6)
    p.add_argument("--top_p", type=float, default=0.95)
    p.add_argument("--gpu_memory_utilization", type=float, default=0.85)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--chunk", type=int, default=64)
    p.add_argument("--limit", type=int, default=0, help="first N questions only, for smoke tests")
    p.add_argument("--stop_at_asking", action="store_true", default=False,
                   help="end the generation at </asking> and give the question to the judge")
    args = p.parse_args()

    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams

    with open(args.data_file, encoding="utf-8") as f:
        data = json.load(f)["data"]
    items = list(enumerate(data))[: args.limit or None]
    done = set()
    if os.path.exists(args.output):
        with open(args.output) as f:
            done = {json.loads(line)["index"] for line in f if line.strip()}
    pending = [(i, it) for i, it in items if i not in done]
    print(f"Abg-CoQA: {len(items)} questions, pending {len(pending)}")
    if not pending:
        return

    tok = AutoTokenizer.from_pretrained(args.model)
    llm = LLM(model=args.model, dtype="bfloat16", gpu_memory_utilization=args.gpu_memory_utilization,
              max_model_len=MAX_MODEL_LEN, seed=args.seed)
    os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
    for start in range(0, len(pending), args.chunk):
        chunk = pending[start:start + args.chunk]
        prompts, params, rows = [], [], []
        for i, item in chunk:
            question = item["target_turn"]["question"]
            prompt = (f"Can you help me answer a question about the following story?\n\n{item['story']}\n\n"
                      f"My question is: {question}")
            ids = tok.apply_chat_template([{"role": "system", "content": SYSTEM_PROMPT},
                                           {"role": "user", "content": prompt}],
                                          add_generation_prompt=True, enable_thinking=True, tokenize=True)
            ids = list(ids["input_ids"] if hasattr(ids, "keys") else ids)
            if MAX_MODEL_LEN - len(ids) <= 0:
                raise ValueError(f"question {i}: the prompt has {len(ids)} tokens")
            prompts.append({"prompt_token_ids": ids})
            stop = dict(stop=["</asking>"], include_stop_str_in_output=True) if args.stop_at_asking else {}
            params.append(SamplingParams(temperature=args.temperature, top_p=args.top_p,
                                         max_tokens=MAX_MODEL_LEN - len(ids), skip_special_tokens=False, **stop))
            rows.append({"index": i, "id": item["id"], "question": question, "prompt": prompt,
                         "ground_truths": item["target_turn"]["answer"], "ambiguity": item["ambiguity"],
                         "prompt_tokens": len(ids)})
        outs = llm.generate(prompts, params, use_tqdm=False)
        with open(args.output, "a", encoding="utf-8") as f:
            for row, out in zip(rows, outs):
                o = out.outputs[0]
                final = "<think>\n" + o.text
                row.update(final_response=final, prediction=final.split("</think>")[-1].strip(),
                           finish_reason=o.finish_reason, output_tokens=len(o.token_ids))
                row["response"] = row["prediction"]
                if args.stop_at_asking:
                    stopped = o.text.endswith("</asking>")
                    asked = re.findall(r"<asking>(.*?)</asking>", o.text, re.DOTALL) if stopped else []
                    row.update(asking=asked[-1].strip() if asked else None, stray_stop=stopped and not asked)
                    if asked:
                        row["response"] = row["asking"]
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
        print(f"{min(start + args.chunk, len(pending))}/{len(pending)}")


if __name__ == "__main__":
    main()
