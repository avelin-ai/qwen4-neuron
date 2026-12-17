"""Generation parity of qwen4_generate on the tiny random Qwen4 (CPU, fp32).

Checks (JSON report):
  prefill_vs_port   run() over a whole prompt == the port's one-shot forward (causal; indexed with budget 16)
  steps_vs_prefill  feeding the text one token at a time (and in uneven chunks) == one prefill of the whole text
  vs_transformers   prefill + one-token steps against transformers' own cache path (DynamicCache), per step;
                    QSA in the reference set to its deterministic tie mode (= the port's rule)
  greedy_tokens     greedy generation with a random lm_head: same tokens as transformers
Run: python tests/test_generate_tiny.py --out results/tests/generate_tiny.json
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import qwen4_neuron as qn  # noqa: E402
import qwen4_generate as qg  # noqa: E402
from test_parity_tiny import build_pair, our_forward, stats  # noqa: E402

from transformers.cache_utils import DynamicCache  # noqa: E402
from transformers.models.qwen4_moe import modeling_qwen4_moe as ref_mod  # noqa: E402

TOL = 2e-4


def deterministic_reference():
    orig = ref_mod.select_topk_indices
    ref_mod.select_topk_indices = lambda scores, budget, deterministic=False: orig(scores, budget, True)


def prompt(t, seed):
    g = torch.Generator().manual_seed(seed)
    ids = torch.randint(3, 512, (1, t), generator=g)
    ids[0, t // 3] = 2  # an EOS inside: n-gram segment reset
    return ids


def run_steps(model, ids, chunks):
    st, outs, p = qg.GenState(), [], 0
    for n in chunks:
        outs.append(qg.run(model, ids[:, p:p + n], st))
        p += n
    return torch.cat(outs, dim=1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    torch.set_num_threads(8)
    deterministic_reference()
    rep = {"started": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "checks": {}}
    ck = rep["checks"]
    cases = [("causal", 4096, (5, 64, 130)), ("indexed", 16, (17, 40, 100))]
    for mode, budget, lengths in cases:
        hf_cfg, ref, ours, _, _ = build_pair(budget=budget, seed=1)
        for t in lengths:
            ids = prompt(t, seed=t)
            with torch.no_grad():
                port = our_forward(ours, ids, attention="indexed" if mode == "indexed" else "causal")
                pre = qg.run(ours, ids, qg.GenState())
                ones = run_steps(ours, ids, [1] * t)
                uneven = run_steps(ours, ids, [max(1, t // 3), 1, 7, t] if t > 9 else [1] * t)[:, :t]
                # transformers: prefill of the first half, then one token at a time with its cache
                h0 = t // 2
                cache = DynamicCache(config=hf_cfg)
                r = [ref(input_ids=ids[:, :h0], cache=cache, use_cache=True).last_hidden_state]
                for i in range(h0, t):
                    r.append(ref(input_ids=ids[:, i:i + 1], cache=cache, use_cache=True).last_hidden_state)
                ref_steps = torch.cat(r, dim=1)
                ref_full = ref(input_ids=ids).last_hidden_state
            ck[f"{mode} T={t}"] = {
                "prefill_vs_port": stats(pre, port),
                "steps_vs_prefill": stats(ones, pre),
                "uneven_vs_prefill": stats(uneven, pre),
                "ours_steps_vs_transformers_steps": stats(ones, ref_steps),
                "transformers_steps_vs_its_prefill": stats(ref_steps, ref_full),
                "ours_prefill_vs_transformers_prefill": stats(pre, ref_full),
            }
        # greedy generation with a random lm_head
        g = torch.Generator().manual_seed(7)
        head = torch.randn(512, hf_cfg.hidden_size, generator=g) * hf_cfg.hidden_size ** -0.5
        ids = prompt(lengths[-1] // 2, seed=99)
        toks, logits, _ = qg.generate(ours, head, ids, max_new=24)
        with torch.no_grad():
            cache = DynamicCache(config=hf_cfg)
            h = ref(input_ids=ids, cache=cache, use_cache=True).last_hidden_state
            rtoks, rlog = [], []
            for _ in range(24):
                lg = (h[:, -1] @ head.T)[0]
                rlog.append(lg)
                rtoks.append(int(lg.argmax()))
                h = ref(input_ids=torch.tensor([[rtoks[-1]]]), cache=cache, use_cache=True).last_hidden_state
        ck[f"{mode} greedy"] = {"same_tokens": toks == rtoks, "ours": toks, "ref": rtoks,
                                "logits": stats(logits, torch.stack(rlog))}
    flat = {f"{k}/{m}": v for k, d in ck.items() for m, v in d.items() if isinstance(v, dict)}
    bad = [k for k, v in flat.items() if "max_abs" in v and v["max_abs"] > TOL and "vs_its_prefill" not in k]
    bad += [k for k, d in ck.items() if "same_tokens" in d and not d["same_tokens"]]
    rep["pass"] = not bad
    rep["failed"] = bad
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(rep, indent=1))
    for k, v in flat.items():
        if "max_abs" in v:
            print(f"{k:60s} max_abs {v['max_abs']:.2e}")
    for k, d in ck.items():
        if "same_tokens" in d:
            print(k, "same tokens:", d["same_tokens"], "logits max_abs", f"{d['logits']['max_abs']:.2e}")
    print("PASS" if not bad else f"FAILED: {bad}")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
