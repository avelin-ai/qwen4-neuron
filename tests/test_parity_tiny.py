"""Parity of qwen4_neuron against transformers' Qwen4 on a tiny random config (CPU).

Checks, each printed as one line of the JSON report:
  causal         final hidden state, several lengths around the 64-token chunk boundary (QSA budget >= T)
  indexed        QSA indexer active (budget < T) against the reference indexer
  noncausal      block-bidirectional mask against the reference with the same mask patched in
  padding        right-padded batch against each row alone
  moe_capacity   capacity=None never drops; a small capacity reports drops
  inverse        unit_lower_inverse against torch.linalg.solve_triangular on realistic chunks
  bf16           both implementations in bf16, against the fp32 reference
  backward       gradients flow (LoRA-style training) and are finite
Run: python tests/test_parity_tiny.py --out results/tests/parity_tiny.json
"""
from __future__ import annotations

import argparse
import json
import platform
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import qwen4_neuron as qn  # noqa: E402

import transformers  # noqa: E402
from transformers.models.qwen4_moe import modeling_qwen4_moe as ref_mod  # noqa: E402
from transformers.models.qwen4_moe.configuration_qwen4_moe import Qwen4MoeTextConfig  # noqa: E402


def tiny_config(budget: int = 4096, layers: int = 8, attn_impl: str = "eager") -> Qwen4MoeTextConfig:
    types = (["linear_attention"] * 3 + ["full_attention"]) * (layers // 4)
    cfg = Qwen4MoeTextConfig(
        vocab_size=512, hidden_size=64, num_hidden_layers=layers, layer_types=types,
        num_attention_heads=4, num_key_value_heads=2, head_dim=32,
        rope_parameters={"rope_type": "default", "rope_theta": 1e7, "partial_rotary_factor": 0.25,
                         "mrope_section": [2, 1, 1], "mrope_interleaved": True},
        linear_conv_kernel_dim=4, linear_key_head_dim=16, linear_num_key_heads=2,
        linear_num_value_heads=4, linear_value_head_dim=16, output_gate_type="sigmoid",
        num_experts=16, num_experts_per_tok=4, moe_intermediate_size=32, shared_expert_intermediate_size=32,
        hc_count=4, hc_lowrank=16, ple_layer_ids=[2], ple_embed_dim=64, ple_conv_kernel_size=4,
        ngram_size=3, heads_per_ngram=8, ngram_vocab_size_base=1000, make_ngram_vocab_size_divisible_by=64,
        indexer_budget=budget, indexer_compress_ratio=4, indexer_head_dim=16, indexer_n_heads=2,
        indexer_kv_heads=1, eos_token_id=2, bos_token_id=2, pad_token_id=None, rms_norm_eps=1e-6,
        mtp_num_hidden_layers=0,
    )
    cfg._attn_implementation = attn_impl
    return cfg


def build_pair(budget: int, seed: int = 0):
    torch.manual_seed(seed)
    hf_cfg = tiny_config(budget)
    ref = ref_mod.Qwen4MoeTextModel(hf_cfg).eval()
    g = torch.Generator().manual_seed(seed + 1)
    with torch.no_grad():
        for name, p in ref.named_parameters():
            if name.endswith("A_log"):
                p.copy_(torch.empty(p.shape).uniform_(0.01, 16, generator=g).log())
            elif name.endswith("dt_bias"):
                p.copy_(torch.rand(p.shape, generator=g))
            elif p.ndim == 1:
                p.copy_(0.1 * torch.randn(p.shape, generator=g))
            else:
                p.copy_(torch.randn(p.shape, generator=g) * (p.shape[-1] ** -0.5))
    ours = qn.Qwen4TextModel(qn.Qwen4TextConfig.from_hf(hf_cfg)).eval()
    missing, unexpected = ours.load_state_dict(qn.remap_checkpoint_keys(ref.state_dict(), prefix=""), strict=False)
    return hf_cfg, ref, ours, missing, unexpected


def our_forward(model, ids, valid=None, attention="causal", block_ids=None):
    valid = torch.ones_like(ids) if valid is None else valid
    ple = next(l.ple for l in model.layers if l.ple is not None)
    ng = qn.ngram_ids(ids, valid, ple.tables)
    out, _ = model(ids, valid, ng, attention=attention, block_ids=block_ids)
    return out


def stats(a, b):
    a, b = a.float(), b.float()
    d = (a - b).abs()
    cos = torch.nn.functional.cosine_similarity(a.reshape(-1, a.shape[-1]), b.reshape(-1, b.shape[-1]), dim=-1)
    return {"max_abs": float(d.max()), "mean_abs": float(d.mean()), "ref_scale": float(b.abs().mean()),
            "min_cos": float(cos.min())}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    torch.set_num_threads(8)
    report = {"versions": {"torch": torch.__version__, "transformers": transformers.__version__,
                           "python": platform.python_version(), "machine": platform.machine()},
              "started": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "checks": {}}
    checks = report["checks"]
    tol = 2e-4  # fp32, relative to activations of order 1

    hf_cfg, ref, ours, missing, unexpected = build_pair(budget=4096)
    report["load"] = {"missing": missing, "unexpected": unexpected}
    torch.manual_seed(5)

    # causal, dense equals QSA
    res = {}
    for t in (1, 5, 63, 64, 65, 130, 257):
        ids = torch.randint(3, 512, (2, t))
        ids[0, t // 2] = 2  # an EOS inside the prompt exercises the n-gram segment reset
        with torch.no_grad():
            a = our_forward(ours, ids)
            b = ref(input_ids=ids).last_hidden_state
        res[t] = stats(a, b)
    checks["causal"] = {"by_length": res, "pass": all(r["max_abs"] < tol for r in res.values())}

    # indexed: budget 16 < T
    _, ref_i, ours_i, _, _ = build_pair(budget=16, seed=1)
    res, res_index = {}, {}
    for t in (17, 40, 100):
        ids = torch.randint(3, 512, (1, t))
        with torch.no_grad():
            qn.QSAIndexer.zero_ties = "topk"  # the reference's own tie order (equal on the same CPU)
            ref_h = ref_i(input_ids=ids).last_hidden_state
            res[t] = stats(our_forward(ours_i, ids, attention="indexed"), ref_h)
            qn.QSAIndexer.zero_ties = "index"  # the port's deterministic rule: differs only where zero-score ties
            res_index[t] = stats(our_forward(ours_i, ids, attention="indexed"), ref_h)  # are cut by the budget
    checks["indexed"] = {"by_length": res, "pass": all(r["max_abs"] < tol for r in res.values()),
                         "info_zero_ties_by_index": res_index}
    # and the dense path must refuse T > budget
    try:
        our_forward(ours_i, torch.randint(3, 512, (1, 40)))
        checks["indexed"]["dense_refuses_long"] = False
    except ValueError:
        checks["indexed"]["dense_refuses_long"] = True

    # noncausal: patch the reference's top-k mask with the same block mask
    t, prefix = 90, 50
    ids = torch.randint(3, 512, (1, t))
    blocks = torch.where(torch.arange(t) < prefix, 0, 1)[None]
    block_mask = qn.full_attention_mask(torch.ones(1, t), "noncausal", blocks)
    orig = ref_mod.build_attention_mask_from_topk

    def patched(config, topk_indices, query_states, kv_length):
        return torch.where(block_mask, 0.0, torch.finfo(query_states.dtype).min).to(query_states.dtype)

    ref_mod.build_attention_mask_from_topk = patched
    try:
        with torch.no_grad():
            b = ref(input_ids=ids).last_hidden_state
    finally:
        ref_mod.build_attention_mask_from_topk = orig
    with torch.no_grad():
        a = our_forward(ours, ids, attention="noncausal", block_ids=blocks)
        causal = our_forward(ours, ids)
    s = stats(a, b)
    checks["noncausal"] = {**s, "differs_from_causal_after_prefix": float((a - causal)[:, prefix:].abs().max()),
                           "prefix_unchanged_vs_causal_max_abs": None,
                           "pass": s["max_abs"] < tol}
    # prefix tokens: in block_bidirectional the prefix attends bidirectionally within itself, so it differs too;
    # what must hold is that the prefix never sees the suffix: changing a suffix token leaves the prefix unchanged
    ids2 = ids.clone()
    ids2[0, -3] = (ids2[0, -3] + 1) % 509 + 3
    with torch.no_grad():
        a2 = our_forward(ours, ids2, attention="noncausal", block_ids=blocks)
    checks["noncausal"]["prefix_unchanged_vs_causal_max_abs"] = float((a2 - a)[:, :prefix].abs().max())
    checks["noncausal"]["pass"] &= checks["noncausal"]["prefix_unchanged_vs_causal_max_abs"] == 0.0

    # padding: right-padded batch vs rows alone
    lens = [37, 70, 128]
    t = 128
    ids = torch.randint(3, 512, (3, t))
    valid = torch.zeros(3, t, dtype=torch.long)
    for i, n in enumerate(lens):
        valid[i, :n] = 1
    with torch.no_grad():
        batched = our_forward(ours, ids, valid)
        res = {}
        for i, n in enumerate(lens):
            alone = our_forward(ours, ids[i: i + 1, :n])
            res[n] = stats(batched[i: i + 1, :n], alone)
            res[n]["ref"] = stats(alone, ref(input_ids=ids[i: i + 1, :n]).last_hidden_state)["max_abs"]
    checks["padding"] = {"by_length": res, "pass": all(r["max_abs"] < tol and r["ref"] < tol for r in res.values())}

    # MoE capacity
    ids = torch.randint(3, 512, (2, 64))
    with torch.no_grad():
        ours.set_moe_capacity(None)
        full = our_forward(ours, ids)
        none_dropped = ours.dropped_tokens()
        ours.set_moe_capacity(4)
        small = our_forward(ours, ids)
        dropped = ours.dropped_tokens()
        ours.set_moe_capacity(None)
    checks["moe_capacity"] = {"dropped_at_full_capacity": none_dropped, "dropped_at_capacity_4": dropped,
                              "max_abs_change_with_drops": float((full - small).abs().max()),
                              "pass": none_dropped == 0 and dropped > 0}

    # inverse on realistic chunks: keys l2-normalised, beta in (0, 1), decays from the model's range
    torch.manual_seed(7)
    errs = {}
    # random keys AND strongly correlated keys (as in the real model): the first, nilpotent-product version passed
    # on random keys and failed on correlated ones
    for i in range(24):
        corr = (0.0, 0.5, 0.9, 0.99)[i % 4]
        k = qn.l2norm(corr * torch.randn(4, 1, 128) + (1 - corr) * torch.randn(4, 64, 128))
        beta = corr + (1 - corr) * torch.rand(4, 64)
        g = -torch.rand(4, 64) * torch.empty(4, 1).uniform_(0.01, 3.0)
        cum = g.cumsum(-1)
        upper = torch.ones(64, 64, dtype=torch.bool).triu(1)
        pair = (cum[..., :, None] - cum[..., None, :]).masked_fill(upper, float("-inf")).exp()
        ut = ((k * beta[..., None]) @ k.transpose(-1, -2)) * pair
        rhs = torch.randn(4, 64, 128)
        x1 = torch.linalg.solve_triangular(ut, rhs, upper=False, unitriangular=True)
        x2 = qn.unit_lower_inverse(ut) @ rhs
        errs[corr] = max(errs.get(corr, 0.0), float((x1 - x2).abs().max() / x1.abs().max()))
    checks["inverse"] = {"max_rel_err_by_key_correlation": errs, "pass": max(errs.values()) < 1e-4}

    # bf16
    ids = torch.randint(3, 512, (2, 200))
    with torch.no_grad():
        ref32 = ref(input_ids=ids).last_hidden_state
        ours_bf, ref_bf = qn.Qwen4TextModel(ours.c).eval(), ref_mod.Qwen4MoeTextModel(hf_cfg).eval()
        ours_bf.load_state_dict(ours.state_dict())
        ref_bf.load_state_dict(ref.state_dict())
        ours_bf, ref_bf = ours_bf.to(torch.bfloat16), ref_bf.to(torch.bfloat16)
        a = our_forward(ours_bf, ids)
        b = ref_bf(input_ids=ids).last_hidden_state
    checks["bf16"] = {"ours_vs_ref_bf16": stats(a, b), "ours_bf16_vs_ref_fp32": stats(a, ref32),
                      "ref_bf16_vs_ref_fp32": stats(b, ref32)}
    checks["bf16"]["pass"] = checks["bf16"]["ours_bf16_vs_ref_fp32"]["min_cos"] >= 0.999 * \
        checks["bf16"]["ref_bf16_vs_ref_fp32"]["min_cos"]

    # backward
    ours.train()
    ids = torch.randint(3, 512, (2, 100))
    out = our_forward(ours, ids, attention="noncausal",
                      block_ids=torch.where(torch.arange(100) < 60, 0, 1)[None].expand(2, -1))
    out[:, -1].float().pow(2).mean().backward()
    grads = {n: p.grad for n, p in ours.named_parameters() if p.grad is not None}
    finite = all(torch.isfinite(g).all() for g in grads.values())
    no_grad = [n for n, p in ours.named_parameters() if p.grad is None]
    checks["backward"] = {"params_with_grad": len(grads), "params_without_grad": no_grad, "finite": finite,
                          "pass": finite and all("indexer" in n for n in no_grad)}
    ours.eval()

    report["pass"] = all(c["pass"] for c in checks.values())
    report["finished"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(report, indent=2, default=str))
    for name, c in checks.items():
        print(f"{name:14s} pass={c['pass']}")
    print("ALL PASS" if report["pass"] else "SOME CHECKS FAILED")
    sys.exit(0 if report["pass"] else 1)


if __name__ == "__main__":
    main()
