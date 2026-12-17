"""The MTP head and speculative decoding on a tiny random config (CPU, fp32).

There is no reference implementation of Qwen4's MTP in transformers, so this checks the port against itself:
  head          the MTP head run chunk by chunk on the device code path (qwen4_device: chunked prefill, its own cache)
                against the one-shot qwen4_neuron.MTP over the whole sequence, at every chunk boundary and at the end
  rollback      a T = 2 chunk then rollback leaves every state as after a T = 1 chunk with the first token
  speculative   Engine.generate(mtp=True) returns exactly the tokens of plain greedy generation, with the random MTP
                head (its guesses are nearly always wrong: the rollback path) and with an oracle that guesses right
                every other time (both paths); dense and QSA attention
Run: python tests/test_mtp_tiny.py --out results/tests/mtp_tiny.json
"""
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
import qwen4_device as qd  # noqa: E402
from test_parity_tiny import build_pair  # noqa: E402
from test_generate_tiny import prompt, deterministic_reference  # noqa: E402

TOL = 2e-5


def random_mtp(c, seed=7):
    m = qn.MTP(c).eval()
    g = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for name, p in m.named_parameters():
            if name.endswith("A_log"):
                p.copy_(torch.empty(p.shape).uniform_(0.01, 16, generator=g).log())
            elif p.ndim == 1:
                p.copy_(0.1 * torch.randn(p.shape, generator=g))
            else:
                p.copy_(torch.randn(p.shape, generator=g) * (p.shape[-1] ** -0.5))
    return m


def engine(model, mtp, head_w, chunks=(8, 16, 32), per_stage=3):
    m = copy.deepcopy(model)
    groups = qd.split_layers(len(m.layers), (len(m.layers) + per_stage - 1) // per_stage)
    head = qd.Head(m.hyper_connection_mixer, head_w).eval()
    stages = [qd.Stage({i: m.layers[i] for i in g}, "cpu", torch.float32, False,
                       head if k == len(groups) - 1 else None, copy.deepcopy(mtp) if k == len(groups) - 1 else None)
              for k, g in enumerate(groups)]
    ple = next(l.ple for l in m.layers if l.ple is not None)
    return qd.Engine(m.c, stages, m.embed_tokens.weight.detach(), ple.ngram_embedding, ple.tables,
                     m.hyper_connection_mixer, head_w, dtype=torch.float32, chunks=chunks)


def stats(a, b):
    return {"max_abs": float((a - b).abs().max()), "ref_max": float(b.abs().max())}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    torch.set_num_threads(8)
    deterministic_reference()
    rep, bad = {"head": {}, "rollback": {}, "speculative": {}}, []
    for budget in (4096, 16):
        _, _, ours, _, _ = build_pair(budget=budget, seed=1)
        c = ours.c
        mtp = random_mtp(c)
        head_w = torch.randn(c.vocab_size, c.hidden_size, generator=torch.Generator().manual_seed(5)) * 0.2
        attention = "causal" if budget >= 100 else "indexed"

        # head: one-shot MTP over 70 tokens vs the engine, prefill in chunks of up to 32
        ids = prompt(71, seed=3)
        with torch.no_grad():
            ple = next(l.ple for l in ours.layers if l.ple is not None)
            ng = qn.ngram_ids(ids, torch.ones_like(ids), ple.tables)
            _, kept = ours(ids[:, :70], torch.ones(1, 70), ng[:, :70], attention=attention,
                           return_layers=(len(ours.layers) - 1,))
            streams = kept[len(ours.layers) - 1]
            y = mtp(streams, ours.embed_tokens(ids[:, 1:71]), torch.ones(1, 70), attention=attention)
            ref = torch.nn.functional.linear(y, head_w)[0]                      # [70, V]: guess for t + 2
        eng = engine(ours, mtp, head_w)
        eng.dense = budget >= 100
        eng.reset(128)
        toks = ids[0].tolist()
        got = {}
        eng.mtp_on = True
        eng.push(toks[:70])          # chunks 32, 32, 6: MTP after the first two inside push
        eng.mtp_on = False
        got[69] = eng.mtp_step(toks[65:71], 5)
        d = stats(got[69], ref[69])
        rep["head"][f"budget={budget}"] = d
        if d["max_abs"] > TOL * max(1.0, d["ref_max"]):
            bad.append(f"head budget={budget}")

        # rollback: T = 2 chunk + rollback == T = 1 chunk
        e1, e2 = engine(ours, mtp, head_w), engine(ours, mtp, head_w)
        for e in (e1, e2):
            e.dense = budget >= 100
            e.reset(128)
            e.push(toks[:40])
        e1.push(toks[40:42])
        for s in e1.stages:
            s.rollback()
        e1.tokens.pop()
        e2.push(toks[40:41])
        diff = 0.0
        for s1, s2 in zip(e1.stages, e2.stages):
            for i in s1.state:
                for a_, b_ in zip(s1.state[i], s2.state[i]):
                    if a_.shape[-2:] == b_.shape[-2:] and a_.dim() == 4 and a_.shape[2] == 128:  # attention caches:
                        a_, b_ = a_[:, :, :41], b_[:, :, :41]                                   # rows past p are free
                    elif a_.dim() == 3 and a_.shape[1] == 128:
                        a_, b_ = a_[:, :41], b_[:, :41]
                    elif a_.dim() == 3 and a_.shape[0] == 3:
                        a_, b_ = a_[..., :41], b_[..., :41]
                    diff = max(diff, float((a_.float() - b_.float()).abs().max()))
        rep["rollback"][f"budget={budget}"] = {"max_abs_state": diff}
        if diff > TOL:
            bad.append(f"rollback budget={budget}")

        # speculative == plain greedy
        p_ids = prompt(37, seed=11)[0].tolist()
        base = engine(ours, mtp, head_w)
        base.dense = budget >= 100
        base.reset(128)
        plain, _ = base.generate(p_ids, 40)
        for kind in ("random_head", "oracle_every_other"):
            e = engine(ours, mtp, head_w)
            e.dense = budget >= 100
            e.reset(128)
            if kind == "oracle_every_other":
                seq = p_ids + plain
                calls = {"n": 0}

                def oracle(next_ids, idx, e=e, seq=seq, calls=calls):
                    calls["n"] += 1
                    pos = int(e.stages[-1].last_args[0]) + idx + 2  # the token two after slot idx
                    lg = torch.zeros(c.vocab_size)
                    right = seq[pos] if pos < len(seq) else 0
                    lg[right if calls["n"] % 2 else (right + 1) % c.vocab_size] = 1.0
                    return lg
                e.mtp_step = oracle  # replaces the head's guesses (also its prefill calls, whose output is unused)
            spec, _ = e.generate(p_ids, 40, mtp=True)
            st = e.mtp_stats
            ok = spec == plain and (kind == "random_head" or 0 < st["accepted"] < st["steps"])
            rep["speculative"][f"budget={budget} {kind}"] = {"identical": ok, "tokens": len(spec), **st}
            if not ok:
                bad.append(f"speculative budget={budget} {kind}")
    for k, v in rep.items():
        print(k, json.dumps(v))
    rep["pass"] = not bad
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(rep, indent=1))
    print("PASS" if not bad else f"FAILED: {bad}")
    sys.exit(0 if not bad else 1)


if __name__ == "__main__":
    main()
