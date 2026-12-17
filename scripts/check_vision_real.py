"""The vision encoder on the real checkpoint against transformers' vision tower (CPU): fp32 and bf16, images of
several sizes (each padded to its patch bucket) and a video. Writes a JSON report. The yardstick for bf16 is the
reference tower itself in bf16 (against its fp32): bf16 through 27 blocks moves a few tokens noticeably.
Run: python scripts/check_vision_real.py --model-dir /path/to/Qwen4-35B-A3B --media results/media --out FILE
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import torch
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import qwen4_vision as qv  # noqa: E402
from weights import Weights  # noqa: E402


def stats(a, b):
    a, b = a.float(), b.float()
    cos = torch.nn.functional.cosine_similarity(a, b, dim=-1)
    return {"max_abs": float((a - b).abs().max()), "ref_scale": float(b.abs().mean()), "min_cos": float(cos.min()),
            "mean_cos": float(cos.mean()), "tokens": int(a.shape[0])}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--media", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    torch.set_num_threads(8)
    from transformers import AutoModel
    from transformers.models.qwen4_moe.configuration_qwen4_moe import Qwen4MoeVisionConfig
    d, media = Path(a.model_dir), Path(a.media)
    vcfg = json.loads((d / "config.json").read_text())["vision_config"]
    hcfg = Qwen4MoeVisionConfig(**vcfg)
    hcfg._attn_implementation = "eager"
    ref = AutoModel.from_config(hcfg).eval()
    w = Weights(d)
    sd = {k[len("model.visual."):]: w.get(k) for k in w.map if k.startswith("model.visual.")}
    ref.load_state_dict(sd)
    import copy
    ref16 = copy.deepcopy(ref).to(torch.bfloat16)
    enc32 = qv.load_encoder(d, torch.float32)
    enc16 = qv.load_encoder(d, torch.bfloat16)
    image_proc, video_proc = qv.processors(d)
    rep = {"buckets": qv.PATCH_BUCKETS, "max_pixels": qv.MAX_PIXELS, "cases": {}}
    cases = []
    shapes = Image.open(media / "shapes.png").convert("RGB")
    for name, size in (("shapes_640x480", None), ("shapes_256x192", (256, 192)), ("shapes_2000x1500", (2000, 1500))):
        im = shapes if size is None else shapes.resize(size)
        f = image_proc(images=[im], return_tensors="pt")
        cases.append((name, f["pixel_values"], f["image_grid_thw"]))
    frames = [Image.open(p).convert("RGB") for p in sorted((media / "ball").glob("frame_*.png"))]
    import numpy as np
    v = video_proc(videos=[np.stack([np.asarray(x) for x in frames])], return_tensors="pt", do_sample_frames=False)
    cases.append(("ball_video", v["pixel_values_videos"], v["video_grid_thw"]))
    for name, px, grid in cases:
        t0 = time.time()
        with torch.no_grad():
            r = ref(px, grid_thw=grid).pooler_output
            r16 = ref16(px.to(torch.bfloat16), grid_thw=grid).pooler_output
            o32 = qv.encode(enc32.c, lambda *x: enc32(*x), px, grid)
            o16 = qv.encode(enc16.c, lambda *x: enc16(*[y.to(torch.bfloat16) if y.is_floating_point() else y
                                                         for y in x]), px, grid)
        rep["cases"][name] = {"grid_thw": grid[0].tolist(), "fp32": stats(o32, r), "bf16": stats(o16, r),
                              "reference_bf16": stats(r16, r),
                              "seconds": round(time.time() - t0, 1)}
        print(name, json.dumps(rep["cases"][name]), flush=True)
    ok = all(c["fp32"]["min_cos"] > 0.99999 and c["bf16"]["mean_cos"] >= c["reference_bf16"]["mean_cos"] - 1e-3
             for c in rep["cases"].values())
    rep["pass"] = ok
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(rep, indent=1))
    print("PASS" if ok else "FAILED")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
