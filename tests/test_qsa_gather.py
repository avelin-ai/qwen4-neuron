"""QSA through index lists ("gather", memory linear in the length) against the [T, T] mask path and
against transformers (deterministic tie mode), tiny random Qwen4, CPU fp32.

Checks (JSON report):
  short   budget 16, T in 17..300: port forward gather vs mask vs transformers; generation (steps) gather vs mask
  long    budget 2048 (the real one), T = 6000: gather vs mask vs transformers (prefill), plus 8 one-token steps
  scale   budget 2048, T = 32768: gather runs (the mask path would need a 32k x 32k mask per layer); time and peak RSS
Run: python tests/test_qsa_gather.py --out results/tests/qsa_gather_tiny.json
"""
from __future__ import annotations

import argparse
import json
import resource
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import qwen4_neuron as qn  # noqa: E402
import qwen4_generate as qg  # noqa: E402
from test_parity_tiny import build_pair, our_forward, stats  # noqa: E402
from test_generate_tiny import deterministic_reference, prompt  # noqa: E402

TOL = 2e-4


def fwd(model, ids, impl):
    qn.QSAIndexer.impl = impl
    with torch.no_grad():
        return our_forward(model, ids, attention="indexed")


def steps(model, ids, head, impl):
    """prefill all but the last k tokens, then one at a time; returns hidden states of the stepped tokens."""
    qn.QSAIndexer.impl = impl
    k = 8
    st = qg.GenState()
    qg.run(model, ids[:, :-k], st)
    return torch.cat([qg.run(model, ids[:, i:i + 1], st) for i in range(ids.shape[1] - k, ids.shape[1])], dim=1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--scale-len", type=int, default=32768)
    a = ap.parse_args()
    torch.set_num_threads(8)
    deterministic_reference()
    rep = {"started": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "checks": {}}
    ck = rep["checks"]

    for budget, lengths in ((16, (17, 40, 100, 300)), (2048, (6000,))):
        hf_cfg, ref, ours, _, _ = build_pair(budget=budget, seed=1)
        for t in lengths:
            ids = prompt(t, seed=t)
            gat, msk = fwd(ours, ids, "gather"), fwd(ours, ids, "mask")
            with torch.no_grad():
                r = ref(input_ids=ids).last_hidden_state
            sg, sm = steps(ours, ids, None, "gather"), steps(ours, ids, None, "mask")
            ck[f"budget={budget} T={t}"] = {"gather_vs_mask": stats(gat, msk), "gather_vs_transformers": stats(gat, r),
                                           "steps_gather_vs_mask": stats(sg, sm),
                                           "steps_gather_vs_prefill": stats(sg, gat[:, -8:])}
            print(f"budget={budget} T={t}", {k: f"{v['max_abs']:.1e}" for k, v in ck[f'budget={budget} T={t}'].items()},
                  flush=True)

    # scale: the real budget at a length where the mask path is out of reach
    hf_cfg, ref, ours, _, _ = build_pair(budget=2048, seed=1)
    ids = prompt(a.scale_len, seed=3)
    t0 = time.time()
    out = fwd(ours, ids, "gather")
    st = qg.GenState()
    qn.QSAIndexer.impl = "gather"
    qg.run(ours, ids[:, :-4], st)
    last = torch.cat([qg.run(ours, ids[:, i:i + 1], st) for i in range(a.scale_len - 4, a.scale_len)], dim=1)
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss  # bytes on macOS, KiB on Linux
    peak_gb = rss / 2 ** 30 if sys.platform == "darwin" else rss / 2 ** 20
    ck[f"scale T={a.scale_len}"] = {"seconds": round(time.time() - t0, 1), "peak_rss_gb": round(peak_gb, 2),
                                   "finite": bool(torch.isfinite(out).all()),
                                   "steps_vs_prefill": stats(last, out[:, -4:])}
    print("scale", ck[f"scale T={a.scale_len}"], flush=True)

    bad = [f"{k}/{m}" for k, d in ck.items() for m, v in d.items()
           if isinstance(v, dict) and "max_abs" in v and v["max_abs"] > TOL]
    bad += [k for k, d in ck.items() if d.get("finite") is False]
    rep["pass"], rep["failed"] = not bad, bad
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(rep, indent=1))
    print("PASS" if not bad else f"FAILED: {bad}")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
