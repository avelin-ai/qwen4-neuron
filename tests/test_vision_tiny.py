"""Images and video: the port against transformers' Qwen4MoeModel on a tiny random config (CPU, fp32).

Checks, each printed as one line of the JSON report:
  encoder        VisionEncoder through `encode` (bucket padding, one call per image / frame pair) against the
                 reference vision tower, for an image and a two-frame-pair video
  rope           the M-RoPE positions of a prompt with an image and a video against the reference's get_rope_index
  forward        the whole model, one shot, with the visual embeddings and positions, against the reference
  incremental    the same prompt then text tokens one by one (qwen4_generate.run) against the one-shot forward:
                 positions after the visuals continue from the largest one
  engine         the device code path on the CPU (qwen4_device.Engine, chunked prefill + decode, dense and QSA)
                 against the one-shot forward
With the QSA budget below the length, the reference picks among zero-score groups in torch.topk's order, which
depends on the tensor length; so forward uses that order (zero_ties="topk") against the reference, and incremental /
engine use the port's deterministic order against the port's own one-shot forward (as tests/test_device_tiny.py).
Run: python tests/test_vision_tiny.py --out results/tests/vision_tiny.json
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
import qwen4_generate as qg  # noqa: E402
import qwen4_device as qd  # noqa: E402
import qwen4_vision as qv  # noqa: E402

from transformers.models.qwen4_moe import modeling_qwen4_moe as ref_mod  # noqa: E402
from transformers.models.qwen4_moe.configuration_qwen4_moe import Qwen4MoeConfig, Qwen4MoeVisionConfig  # noqa: E402
from test_parity_tiny import tiny_config, stats  # noqa: E402

IMG, VID, VS, VE = 500, 501, 502, 503
TOL = 2e-4


def build(budget: int, seed: int = 0):
    torch.manual_seed(seed)
    text = tiny_config(budget)
    vis = Qwen4MoeVisionConfig(depth=2, hidden_size=64, num_heads=4, intermediate_size=96,
                               hidden_act="gelu_pytorch_tanh", in_channels=3, patch_size=16, temporal_patch_size=2,
                               spatial_merge_size=2, out_hidden_size=64, num_position_embeddings=64)
    cfg = Qwen4MoeConfig(text_config=text.to_dict(), vision_config=vis.to_dict(), image_token_id=IMG,
                         video_token_id=VID, vision_start_token_id=VS, vision_end_token_id=VE)
    cfg.text_config._attn_implementation = "eager"
    cfg.vision_config._attn_implementation = "eager"
    cfg._attn_implementation = "eager"
    ref = ref_mod.Qwen4MoeModel(cfg).eval()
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
                p.copy_(torch.randn(p.shape, generator=g) * (p[0].numel() ** -0.5))
    ours = qn.Qwen4TextModel(qn.Qwen4TextConfig.from_hf(cfg.text_config)).eval()
    ours.load_state_dict(qn.remap_checkpoint_keys(ref.language_model.state_dict(), prefix=""), strict=False)
    vc = qv.VisionConfig.from_hf(cfg.vision_config)
    enc = qv.VisionEncoder(vc).eval()
    enc.load_state_dict(ref.visual.state_dict())
    return ref, ours, enc, vc


def sample(seed: int = 3):
    """A prompt with an 8x8-patch image (16 tokens) and a video of two frame pairs of 4x6 patches (6 tokens each)."""
    g = torch.Generator().manual_seed(seed)
    img_grid, vid_grid = torch.tensor([[1, 8, 8]]), torch.tensor([[2, 4, 6]])
    px_img = torch.randn(64, 3 * 2 * 16 * 16, generator=g)
    px_vid = torch.randn(48, 3 * 2 * 16 * 16, generator=g)
    t = lambda n: torch.randint(3, 400, (n,), generator=g).tolist()  # noqa: E731
    ids = t(5) + [VS] + [IMG] * 16 + [VE] + t(4) + [VS]
    for _ in range(2):  # per frame pair: a timestamp (text tokens), then the frame's pads
        ids += t(3) + [VS] + [VID] * 6 + [VE]
    ids += [VE] + t(6)
    return ids, img_grid, vid_grid, px_img, px_vid


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    torch.set_num_threads(8)
    qn.QSAIndexer.zero_ties = "topk"  # the reference's own tie order (equal on the same CPU)
    rep, bad = {}, []

    ref, ours, enc, vc = build(budget=4096)
    ids, ig, vg, pi, pv = sample()
    run = lambda *x: enc(*x)  # noqa: E731
    with torch.no_grad():
        r_img = ref.visual(pi, grid_thw=ig).pooler_output
        r_vid = ref.visual(pv, grid_thw=vg).pooler_output
        o_img = qv.encode(vc, run, pi, ig, buckets=(16, 32, 128))
        o_vid = qv.encode(vc, run, pv, vg, buckets=(16, 32, 128))
    rep["encoder"] = {"image": stats(o_img, r_img), "video": stats(o_vid, r_vid)}
    bad += [k for k, v in rep["encoder"].items() if v["max_abs"] > TOL]

    types = [1 if i == IMG else 2 if i == VID else 0 for i in ids]
    ids_t, types_t = torch.tensor([ids]), torch.tensor([types])
    r_pos, _ = ref.get_rope_index(ids_t, types_t, image_grid_thw=ig, video_grid_thw=vg)
    o_pos = qv.rope_positions(ids, types, [[8, 8], [4, 6], [4, 6]], 2)
    rep["rope"] = {"equal": bool(torch.equal(r_pos, o_pos)), "max_position": int(o_pos.max()), "tokens": len(ids)}
    if not rep["rope"]["equal"]:
        bad.append("rope")

    feats = torch.cat([o_img, o_vid], 0)
    vmask = torch.tensor([[t != 0 for t in types]])
    for budget in (4096, 16):
        ref_b, ours_b, enc_b, _ = build(budget=budget, seed=1)
        with torch.no_grad():
            fi = qv.encode(vc, lambda *x: enc_b(*x), pi, ig, buckets=(64,))
            fv = qv.encode(vc, lambda *x: enc_b(*x), pv, vg, buckets=(32,))
            f = torch.cat([fi, fv], 0)
            r_h = ref_b(input_ids=ids_t, pixel_values=pi, image_grid_thw=ig, pixel_values_videos=pv,
                        video_grid_thw=vg, mm_token_type_ids=types_t).last_hidden_state[0]
            ple = next(l.ple for l in ours_b.layers if l.ple is not None)
            ng = qn.ngram_ids(ids_t, torch.ones_like(ids_t), ple.tables)
            attention = "causal" if budget >= len(ids) else "indexed"
            o_h, _ = ours_b(ids_t, torch.ones_like(ids_t), ng, attention=attention, position_ids=o_pos,
                            visual=(vmask, f))
            key = f"budget={budget}"
            rep.setdefault("forward", {})[key] = stats(o_h[0], r_h)
            qn.QSAIndexer.zero_ties = "index"
            own, _ = ours_b(ids_t, torch.ones_like(ids_t), ng, attention=attention, position_ids=o_pos,
                            visual=(vmask, f))
            own = own[0]
            # incremental: the prompt up to the last 6 text tokens, then one token at a time
            n_p = len(ids) - 6
            m = copy.deepcopy(ours_b)
            st = qg.GenState()
            hs = [qg.run(m, ids_t[:, :n_p], st, rpos=o_pos[..., :n_p], visual=(vmask[:, :n_p], f))[0]]
            hs += [qg.run(m, ids_t[:, k:k + 1], st)[0] for k in range(n_p, len(ids))]
            rep.setdefault("incremental", {})[key] = stats(torch.cat(hs, 0), own)
            # the device path on the CPU
            for dense in (True, False):
                mm = copy.deepcopy(ours_b)
                groups = qd.split_layers(len(mm.layers), 3)
                stages = [qd.Stage({i: mm.layers[i] for i in g}, "cpu", torch.float32, False) for g in groups]
                pl = next(l.ple for l in mm.layers if l.ple is not None)
                eng = qd.Engine(mm.c, stages, mm.embed_tokens.weight.detach(), pl.ngram_embedding, pl.tables,
                                mm.hyper_connection_mixer, torch.zeros(1, mm.c.hidden_size), dtype=torch.float32,
                                chunks=(8, 16, 32))
                eng.dense = dense
                eng.reset(128)
                h_pre = eng.push(ids[:n_p], keep="all", rpos=o_pos[..., :n_p], visual=(vmask[:, :n_p], f))
                h_dec = torch.cat([eng.push([t]) for t in ids[n_p:]], 0)
                rep.setdefault("engine", {})[f"{key} dense={dense}"] = stats(torch.cat([h_pre, h_dec], 0), own)
            qn.QSAIndexer.zero_ties = "topk"
    for sect in ("forward", "incremental", "engine"):
        bad += [f"{sect} {k}" for k, v in rep[sect].items() if v["max_abs"] > TOL]
    for k, v in rep.items():
        print(k, json.dumps(v))
    rep["pass"] = not bad
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(rep, indent=1))
    print("PASS" if not bad else f"FAILED: {bad}")
    sys.exit(0 if not bad else 1)


if __name__ == "__main__":
    main()
