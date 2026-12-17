"""Simple batching (qwen4_device.Engine.serve) on a tiny random config (CPU, fp32).

  text          7 requests of different lengths through 3 slots (slots free up and are reused on the fly): every
                answer equals the answer generated alone (Engine.generate), dense attention and QSA
  multimodal    a prompt with an image and a video among text prompts: its M-RoPE positions continue per slot
Run: python tests/test_batch_tiny.py --out results/tests/batch_tiny.json
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import qwen4_neuron as qn  # noqa: E402
import qwen4_vision as qv  # noqa: E402
from test_parity_tiny import build_pair  # noqa: E402
from test_generate_tiny import prompt, deterministic_reference  # noqa: E402
from test_mtp_tiny import engine, random_mtp  # noqa: E402
import test_vision_tiny as tv  # noqa: E402


def compare(eng_factory, reqs, max_new, slots, eos):
    alone = {}
    for r in reqs:
        e = eng_factory()
        e.reset(128)
        toks, _ = e.generate(r["ids"], max_new, eos, rpos=r.get("rpos"), visual=r.get("visual"))
        alone[r["id"]] = toks
    e = eng_factory()
    e.reset(128)
    got, stats = e.serve(reqs, max_new, slots, eos, lmax=128)
    same = {k: got[k]["tokens"] == alone[k] for k in alone}
    return same, stats, {k: len(v) for k, v in alone.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    torch.set_num_threads(8)
    deterministic_reference()
    rep, bad = {"text": {}, "multimodal": {}}, []
    for budget in (4096, 16):
        _, _, ours, _, _ = build_pair(budget=budget, seed=1)
        head_w = torch.randn(ours.c.vocab_size, ours.c.hidden_size, generator=torch.Generator().manual_seed(5)) * 0.2
        mtp = random_mtp(ours.c)
        # an EOS id the random model does emit sometimes, so some requests end early and free their slot
        eos = (7, 11, 13)

        def factory(ours=ours, head_w=head_w, mtp=mtp, budget=budget):
            e = engine(ours, mtp, head_w)
            e.dense = budget >= 100
            return e
        reqs = [{"id": f"r{i}", "ids": prompt(n, seed=20 + i)[0].tolist()}
                for i, n in enumerate((5, 40, 17, 3, 33, 60, 9))]
        same, stats, lens = compare(factory, reqs, 24, 3, eos)
        rep["text"][f"budget={budget}"] = {"identical": same, "answer_tokens": lens, "steps": stats["steps"],
                                          "max_busy": max(stats["busy"])}
        bad += [f"text budget={budget} {k}" for k, v in same.items() if not v]

    # multimodal among text, in the tiny vision config
    for budget in (4096, 16):
        ref, ours, enc, vc = tv.build(budget=budget, seed=1)
        ids, ig, vg, pi, pv = tv.sample()
        types = [1 if i == tv.IMG else 2 if i == tv.VID else 0 for i in ids]
        with torch.no_grad():
            f = torch.cat([qv.encode(vc, lambda *x: enc(*x), pi, ig, buckets=(64,)),
                           qv.encode(vc, lambda *x: enc(*x), pv, vg, buckets=(32,))], 0)
        rpos = qv.rope_positions(ids, types, [[8, 8], [4, 6], [4, 6]], 2)
        vmask = torch.tensor([[t != 0 for t in types]])
        head_w = torch.randn(ours.c.vocab_size, ours.c.hidden_size, generator=torch.Generator().manual_seed(5)) * 0.2
        mtp = random_mtp(ours.c)

        def factory(ours=ours, head_w=head_w, mtp=mtp, budget=budget):
            e = engine(ours, mtp, head_w)
            e.dense = budget >= 100
            return e
        reqs = [{"id": "t0", "ids": prompt(12, seed=3)[0].tolist()},
                {"id": "mm", "ids": ids, "rpos": rpos, "visual": (vmask, f)},
                {"id": "t1", "ids": prompt(30, seed=4)[0].tolist()},
                {"id": "t2", "ids": prompt(7, seed=5)[0].tolist()}]
        same, stats, lens = compare(factory, reqs, 20, 2, ())
        rep["multimodal"][f"budget={budget}"] = {"identical": same, "answer_tokens": lens, "steps": stats["steps"]}
        bad += [f"multimodal budget={budget} {k}" for k, v in same.items() if not v]
    for k, v in rep.items():
        print(k, json.dumps(v))
    rep["pass"] = not bad
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(rep, indent=1))
    print("PASS" if not bad else f"FAILED: {bad}")
    sys.exit(0 if not bad else 1)


if __name__ == "__main__":
    main()
