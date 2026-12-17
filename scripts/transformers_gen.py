"""Greedy answers from `transformers` itself (Qwen4MoeForConditionalGeneration), on CPU, in a chosen dtype.

    python scripts/transformers_gen.py --model-dir weights/Qwen4-35B-A3B --prompts prompts/multilingual.jsonl \
        --ids ru_trainium,ar_def,ar_email --dtype bf16 --out results/gen_multilingual_transformers_bf16_cpu.jsonl

Same chat template (thinking off) and greedy decoding as run.py and chat_cpu.py, same output fields (id, answer,
answer_ids, new_tokens). The router runs in the model dtype, as in transformers. About 4-6 minutes per answer on 32
threads with --dtype bf16, because the reference kernels of transformers are used.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import torch
from transformers.models.qwen4_moe import modeling_qwen4_moe as rm

ap = argparse.ArgumentParser()
ap.add_argument("--model-dir", required=True)
ap.add_argument("--prompts", required=True)
ap.add_argument("--ids", default="")
ap.add_argument("--dtype", default="bf16", choices=("bf16", "fp32"))
ap.add_argument("--max-new", type=int, default=256)
ap.add_argument("--threads", type=int, default=48)
ap.add_argument("--out", required=True)
ap.add_argument("--src", default="src", help="the port's src/ (for its tokenizer loader, as run.py uses)")
a = ap.parse_args()
torch.set_num_threads(a.threads)
dt = torch.bfloat16 if a.dtype == "bf16" else torch.float32
sys.path.insert(0, a.src)
import weights as wt  # noqa: E402
tok = wt.load_tokenizer(Path(a.model_dir))
t0 = time.time()
model = rm.Qwen4MoeForConditionalGeneration.from_pretrained(a.model_dir, dtype=dt, use_kernels=False).eval()
print(f"loaded in {time.time() - t0:.0f}s", flush=True)
want = set(a.ids.split(",")) if a.ids else None
eos = [tok.convert_tokens_to_ids(s) for s in ("<|im_end|>", "<|endoftext|>")]
with open(a.out, "w", encoding="utf-8") as fo:
    for it in map(json.loads, open(a.prompts, encoding="utf-8")):
        if want and it["id"] not in want:
            continue
        ids = tok.apply_chat_template([{"role": "user", "content": it["prompt"]}], add_generation_prompt=True,
                                      tokenize=True, enable_thinking=False)
        ids = list(ids["input_ids"] if hasattr(ids, "keys") else ids)
        t1 = time.time()
        with torch.no_grad():
            out = model.generate(torch.tensor([ids]), max_new_tokens=a.max_new, do_sample=False, eos_token_id=eos)
        toks = out[0, len(ids):].tolist()
        rec = {"id": it["id"], "impl": f"transformers {a.dtype} cpu", "answer": tok.decode(toks), "answer_ids": toks,
               "new_tokens": len(toks), "stopped_on_eos": bool(toks) and toks[-1] in eos,
               "seconds": round(time.time() - t1, 1)}
        fo.write(json.dumps(rec, ensure_ascii=False) + "\n")
        fo.flush()
        print(rec["id"], rec["new_tokens"], rec["seconds"], rec["answer"][:200].replace("\n", " "), flush=True)
