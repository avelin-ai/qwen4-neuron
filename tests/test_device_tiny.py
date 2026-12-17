"""qwen4_device (static-state chunks, cache writes, padding masks, decode MoE gather) against qwen4_generate on
the tiny random Qwen4, CPU fp32. Checks: chunked prefill with padding + one-token decode == one prefill of the whole
text (qwen4_generate.run, itself checked against transformers); dense (budget 4096) and QSA (budget 16). In bf16:
prompts of 341 / 342 tokens in a 512 chunk, then decode steps == one prefill (the count of valid rows is not a bf16
number above 256: a bf16 sum once took the wrong conv tail for odd prompt lengths).
Run: python tests/test_device_tiny.py --out results/tests/device_tiny.json"""
from __future__ import annotations

import argparse
import copy
import json
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import qwen4_neuron as qn  # noqa: E402
import qwen4_generate as qg  # noqa: E402
import qwen4_device as qd  # noqa: E402
from test_parity_tiny import build_pair  # noqa: E402
from test_generate_tiny import prompt, deterministic_reference  # noqa: E402

TOL = 2e-5


def engine_for(model, chunks, layers_per_stage=3, dtype=torch.float32):
    m = copy.deepcopy(model).to(dtype)
    groups = qd.split_layers(len(m.layers), (len(m.layers) + layers_per_stage - 1) // layers_per_stage)
    stages = [qd.Stage({i: m.layers[i] for i in g}, "cpu", dtype, False) for g in groups]
    ple = next(l.ple for l in m.layers if l.ple is not None)
    head = torch.randn(m.c.vocab_size, m.c.hidden_size, generator=torch.Generator().manual_seed(5))
    return qd.Engine(m.c, stages, m.embed_tokens.weight.detach(), ple.ngram_embedding, ple.tables,
                     m.hyper_connection_mixer.float(), head, dtype=dtype, chunks=chunks)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    torch.set_num_threads(8)
    deterministic_reference()
    rep, bad = {}, []
    for budget, total, n_prompt, chunks in [(4096, 60, 45, (8, 16, 32)), (16, 90, 70, (8, 16, 32)),
                                            (16, 40, 3, (8, 16, 32)), (16, 120, 100, (16, 32))]:
        _, _, ours, _, _ = build_pair(budget=budget, seed=1)
        ids = prompt(total, seed=total)
        with torch.no_grad():
            ref = qg.run(copy.deepcopy(ours), ids, qg.GenState())[0]           # [T, H]
        for dense in (True, False):
            eng = engine_for(ours, chunks)
            eng.dense = dense
            eng.reset(128)
            toks = ids[0].tolist()
            h_pre = eng.push(toks[:n_prompt], keep="all")
            h_dec = torch.cat([eng.push([t]) for t in toks[n_prompt:]], 0)
            got = torch.cat([h_pre, h_dec], 0)
            d = float((got - ref).abs().max())
            key = f"budget={budget} T={total} prompt={n_prompt} chunks={chunks} dense={dense}"
            rep[key] = {"max_abs": d, "ref_max": float(ref.abs().max())}
            # the same text again after reset (state really cleared)
            eng.reset(128)
            again = eng.push(toks, keep="all")
            d2 = float((again - ref).abs().max())
            rep[key]["after_reset_all_prefill"] = d2
            print(f"{key:50s} chunked+decode {d:.2e}  reset+prefill {d2:.2e}", flush=True)
            if d > TOL or d2 > TOL:
                bad.append(key)
    # bf16: steps after a padded prompt chunk vs one prefill of the same text (rel. error of the mixer outputs)
    _, _, ours, _, _ = build_pair(budget=4096, seed=1)
    for n_prompt in (341, 342):
        ids = prompt(n_prompt + 6, seed=n_prompt)[0].tolist()
        eng = engine_for(ours, (512,), dtype=torch.bfloat16)
        with torch.no_grad():
            eng.reset(1024)
            eng.push(ids[:n_prompt])
            steps = torch.cat([eng.push([t]) for t in ids[n_prompt:]], 0)
            eng.reset(1024)
            one = eng.push(ids, keep="all")[n_prompt:]
        r = float(((steps - one).norm(dim=-1) / one.norm(dim=-1)).max())
        key = f"bf16 prompt={n_prompt} chunk=512: steps vs one prefill (max rel)"
        rep[key] = r
        print(f"{key:50s} {r:.2e}", flush=True)
        if r > 0.05:
            bad.append(key)
    rep["pass"] = not bad
    rep["failed"] = bad
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(rep, indent=1))
    print("PASS" if not bad else f"FAILED {bad}")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
