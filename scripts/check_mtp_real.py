"""How often the MTP head guesses right on the real checkpoint (CPU, fp32): its acceptance rate in speculative
decoding, measured without an accelerator.

For each prompt with a saved greedy answer (e.g. results/gen_multilingual_cpu_fp32.jsonl), one pass of the trunk over
prompt + answer gives the streams of the last layer; the MTP head over the whole sequence then guesses, at every
answer position t, token t+2. Its guess is "accepted" when it equals the answer's token there. There is no reference
implementation of the head to compare against: a wrong layout shows as a rate near zero, a right one as a high rate.
Run: python scripts/check_mtp_real.py --model-dir /path/to/Qwen4-35B-A3B \\
         --prompts prompts/multilingual.jsonl --answers results/gen_multilingual_cpu_fp32.jsonl --limit 12 --out FILE
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import qwen4_neuron as qn  # noqa: E402
import qwen4_generate as qg  # noqa: E402
from chat_cpu import LazyExperts, load_model  # noqa: E402
from weights import Weights, load_tokenizer  # noqa: E402


def load_mtp(model_dir: Path, c, dtype=torch.float32):
    w = Weights(model_dir)
    with torch.device("meta"):
        m = qn.MTP(c)
    skip = ("mlp.experts.gate_up_proj", "mlp.experts.down_proj")
    state = {k[len("mtp."):]: w.get(k, dtype) for k in w.map if k.startswith("mtp.") and not any(s in k for s in skip)}
    missing, unexpected = m.load_state_dict(state, strict=False, assign=True)
    left = [k for k in missing if "experts" not in k]
    assert not left and not unexpected, (left, unexpected)
    m.layers[0].mlp.experts = LazyExperts(w, "mtp.layers.0.", dtype)
    return m.eval()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--prompts", required=True)
    ap.add_argument("--answers", required=True)
    ap.add_argument("--limit", type=int, default=12)
    ap.add_argument("--min-answer", type=int, default=16, help="skip answers shorter than this")
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    mdir = Path(a.model_dir)
    model, lm_head, c = load_model(mdir)
    mtp = load_mtp(mdir, c)
    tok = load_tokenizer(mdir)
    prompts = {j["id"]: j for j in map(json.loads, open(a.prompts)) if j}
    answers = [j for j in map(json.loads, open(a.answers)) if len(j["answer_ids"]) >= a.min_answer]
    rep, hit, n_all = {"items": []}, 0, 0
    last = len(model.layers) - 1
    for it in answers[: a.limit]:
        t0 = time.time()
        msgs = [{"role": "user", "content": prompts[it["id"]]["prompt"]}]
        ids = tok.apply_chat_template(msgs, add_generation_prompt=True, tokenize=True, enable_thinking=False)
        ids = list(ids["input_ids"] if hasattr(ids, "keys") else ids)
        seq = ids + it["answer_ids"]
        kept = {}
        with torch.no_grad():
            qg.run(model, torch.tensor([seq]), qg.GenState(),
                   layer_hook=lambda i, x: kept.__setitem__("s", x) if i == last else None)
            streams = kept["s"][:, :-1]                                   # slots 0 .. L-2
            nxt = model.embed_tokens(torch.tensor([seq[1:]]))              # token t+1 at slot t
            attention = "causal" if len(seq) - 1 <= c.indexer_budget else "indexed"
            y = mtp(streams, nxt, torch.ones(1, len(seq) - 1), attention=attention)
            guess = F.linear(y[0].float(), lm_head.float()).argmax(-1)    # guess for token t+2 at slot t
        # answer positions: slot t guesses token t+2; count the guesses of answer tokens after the first
        p = len(ids)
        g = guess[p - 1: len(seq) - 2].tolist()                           # slots p-1 .. L-3 -> tokens p+1 .. L-1
        truth = seq[p + 1:]
        h = sum(int(x == y) for x, y in zip(g, truth))
        hit, n_all = hit + h, n_all + len(truth)
        rec = {"id": it["id"], "answer_tokens": len(it["answer_ids"]), "guesses": len(truth), "right": h,
               "rate": round(h / max(len(truth), 1), 3), "seconds": round(time.time() - t0, 1)}
        rep["items"].append(rec)
        print(json.dumps(rec), flush=True)
    rep["overall_rate"] = round(hit / max(n_all, 1), 4)
    rep["guesses"] = n_all
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(rep, indent=1))
    print("overall acceptance", rep["overall_rate"], "over", n_all, "guesses")


if __name__ == "__main__":
    main()
