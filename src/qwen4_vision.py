"""Qwen4's vision encoder (images and video) and multimodal prompts, for the CPU and for one NeuronCore.

The encoder is a 27-block ViT (hidden 1152, 16 heads, 0.45B parameters) with a learned position table resampled to
each image's grid, 2D axial RoPE, and a merger that turns every 2x2 block of 16x16-pixel patches into one 2048-wide
token embedding for the language model. Video frames go in pairs (temporal patch 2); every frame pair is its own
attention sequence, as in the reference (one `cu_seqlens` segment per frame pair).

Static shapes: one call encodes one image or one video frame pair, padded to a bucket of PATCH_BUCKETS patches, with
padding keys masked; a compiled graph per bucket serves any image size up to the largest bucket. The processors cap
the image size so that it fits: `max_pixels` (default 1024 x 1024 pixels = 4096 patches = 1024 tokens). Larger
images are downscaled by the processor, exactly as the reference processor does with its own `max_pixels`.

Host side (CPU, cheap): the reference image / video processors of `transformers` (resize, normalise, patchify), the
position-table interpolation indices and the RoPE angles, the prompt: the chat template emits one image (or video)
pad per visual, which is expanded in token space to the real number of tokens; a video becomes
`<t seconds><|vision_start|>pads<|vision_end|>` per frame pair, as the reference processor does. Then the M-RoPE
positions of the whole prompt: text tokens count up on all three axes, the tokens of an image get (time, row,
column) from the start position, and the next text token continues after the largest position used.
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

PATCH_BUCKETS = (256, 1024, 2048, 4096)  # patches per encoder call (one image or one frame pair); a multiple of 4
MAX_PIXELS = 1024 * 1024           # processor cap: the largest image fits the largest bucket


@dataclass
class VisionConfig:
    depth: int = 27
    hidden_size: int = 1152
    num_heads: int = 16
    intermediate_size: int = 4304
    hidden_act: str = "gelu_pytorch_tanh"
    in_channels: int = 3
    patch_size: int = 16
    temporal_patch_size: int = 2
    spatial_merge_size: int = 2
    out_hidden_size: int = 2048
    num_position_embeddings: int = 2304
    rope_theta: float = 10000.0

    @classmethod
    def from_hf(cls, d) -> "VisionConfig":
        d = d if isinstance(d, dict) else d.to_dict()
        kw = {k: d[k] for k in cls.__dataclass_fields__ if k in d}
        rope = d.get("rope_parameters") or {}
        if "rope_theta" in rope:
            kw["rope_theta"] = rope["rope_theta"]
        return cls(**kw)

    @property
    def head_dim(self) -> int:
        return self.hidden_size // self.num_heads


def _act(name: str):
    if name in ("gelu_pytorch_tanh", "gelu_tanh"):
        return lambda x: F.gelu(x, approximate="tanh")
    if name == "gelu":
        return F.gelu
    raise ValueError(f"unsupported vision activation {name}")


def _rotate_half(x):
    a, b = x.chunk(2, dim=-1)
    return torch.cat([-b, a], dim=-1)


class PatchEmbed(nn.Module):
    """A Conv3d whose stride equals its kernel, so it is a matmul over flattened (C, T, P, P) patches."""

    def __init__(self, c: VisionConfig):
        super().__init__()
        k = (c.temporal_patch_size, c.patch_size, c.patch_size)
        self.proj = nn.Conv3d(c.in_channels, c.hidden_size, kernel_size=k, stride=k, bias=True)

    def forward(self, x):  # x [N, C*T*P*P] in the processor's (C, T, P, P) order
        w = self.proj.weight
        return F.linear(x.to(w.dtype), w.reshape(w.shape[0], -1), self.proj.bias)


class VisionAttention(nn.Module):
    def __init__(self, c: VisionConfig):
        super().__init__()
        self.c = c
        self.qkv = nn.Linear(c.hidden_size, 3 * c.hidden_size, bias=True)
        self.proj = nn.Linear(c.hidden_size, c.hidden_size, bias=True)
        self.block = 1024

    def forward(self, x, cos, sin, keymask):
        """x [N, H]; cos / sin [N, head_dim] (fp32); keymask [N] (1 valid, 0 padding)."""
        c = self.c
        n = x.shape[0]
        q, k, v = self.qkv(x).reshape(n, 3, c.num_heads, c.head_dim).permute(1, 2, 0, 3).unbind(0)  # [h, N, d]
        cs, sn = cos[None].float(), sin[None].float()
        q = (q.float() * cs + _rotate_half(q.float()) * sn).to(x.dtype)
        k = (k.float() * cs + _rotate_half(k.float()) * sn).to(x.dtype)
        bias = torch.where(keymask.bool(), 0.0, torch.finfo(x.dtype).min).to(x.dtype)[None, None]
        outs = []
        for s0 in range(0, n, self.block):  # query blocks: the score matrix of a 4096-patch image is 16 x 4096^2
            sc = torch.matmul(q[:, s0:s0 + self.block], k.transpose(1, 2)) * c.head_dim ** -0.5 + bias
            p = torch.softmax(sc, dim=-1, dtype=torch.float32).to(x.dtype)
            outs.append(torch.matmul(p, v))
        o = torch.cat(outs, 1).transpose(0, 1).reshape(n, -1)
        return self.proj(o)


class VisionMLP(nn.Module):
    def __init__(self, c: VisionConfig):
        super().__init__()
        self.linear_fc1 = nn.Linear(c.hidden_size, c.intermediate_size, bias=True)
        self.linear_fc2 = nn.Linear(c.intermediate_size, c.hidden_size, bias=True)
        self.act = _act(c.hidden_act)

    def forward(self, x):
        return self.linear_fc2(self.act(self.linear_fc1(x)))


class VisionBlock(nn.Module):
    def __init__(self, c: VisionConfig):
        super().__init__()
        self.norm1 = nn.LayerNorm(c.hidden_size, eps=1e-6)
        self.norm2 = nn.LayerNorm(c.hidden_size, eps=1e-6)
        self.attn = VisionAttention(c)
        self.mlp = VisionMLP(c)

    def forward(self, x, cos, sin, keymask):
        x = x + self.attn(self.norm1(x), cos, sin, keymask)
        return x + self.mlp(self.norm2(x))


class PatchMerger(nn.Module):
    def __init__(self, c: VisionConfig):
        super().__init__()
        self.hidden = c.hidden_size * c.spatial_merge_size ** 2
        self.norm = nn.LayerNorm(c.hidden_size, eps=1e-6)
        self.linear_fc1 = nn.Linear(self.hidden, self.hidden)
        self.linear_fc2 = nn.Linear(self.hidden, c.out_hidden_size)

    def forward(self, x):
        x = self.norm(x).reshape(-1, self.hidden)
        return self.linear_fc2(F.gelu(self.linear_fc1(x)))


class VisionEncoder(nn.Module):
    """Parameters under the names of `model.visual.*` in the checkpoint.

    forward(patches [N, C*T*P*P], interp_idx [N, 4], interp_w [N, 4], cos, sin [N, head_dim], valid [N]) ->
    token embeddings [N / 4, out_hidden_size]. N is a bucket size; rows past the image are padding (valid 0): they
    are never attended to, and the merged rows built from them are dropped by the caller."""

    def __init__(self, c: VisionConfig):
        super().__init__()
        self.c = c
        self.patch_embed = PatchEmbed(c)
        self.pos_embed = nn.Embedding(c.num_position_embeddings, c.hidden_size)
        self.blocks = nn.ModuleList([VisionBlock(c) for _ in range(c.depth)])
        self.merger = PatchMerger(c)

    def forward(self, patches, interp_idx, interp_w, cos, sin, valid):
        x = self.patch_embed(patches)
        pos = (self.pos_embed(interp_idx) * interp_w[:, :, None].to(self.pos_embed.weight.dtype)).sum(1)
        x = x + pos.to(x.dtype)
        for blk in self.blocks:
            x = blk(x, cos, sin, valid)
        return self.merger(x)


# ------------------------------------------------------------------------------------------------ host-side inputs
def axial_rope(c: VisionConfig, pos_hw: torch.Tensor):
    """pos_hw [N, 2] (row, column) -> cos, sin [N, head_dim] fp32: the reference's axial 2D RoPE (the same
    frequencies for rows and columns, concatenated, then repeated for the two rotate_half halves)."""
    sd = c.head_dim // 2
    inv = 1.0 / (c.rope_theta ** (torch.arange(0, sd, 2, dtype=torch.float) / sd))
    f = (pos_hw.float()[..., None] * inv).flatten(1)
    f = torch.cat([f, f], dim=-1)
    return f.cos(), f.sin()


def frame_inputs(c: VisionConfig, h: int, w: int):
    """Position-table interpolation (indices, weights) and RoPE angles of one h x w patch frame, in the processor's
    patch order (2x2 merge blocks)."""
    from transformers.vision_utils import get_vision_interpolation_indices_and_weights, get_vision_position_ids
    grid = torch.tensor([[1, h, w]])
    idx, wts = get_vision_interpolation_indices_and_weights(
        grid, num_grid_per_side=int(c.num_position_embeddings ** 0.5), mode="bilinear", align_corners=True,
        spatial_merge_size=c.spatial_merge_size)
    cos, sin = axial_rope(c, get_vision_position_ids(grid, c.spatial_merge_size))
    return idx, wts.float(), cos, sin


def encode(c: VisionConfig, run, pixel_values: torch.Tensor, grid_thw: torch.Tensor, buckets=PATCH_BUCKETS):
    """Encode images or videos: pixel_values [sum(t*h*w), C*T*P*P] and grid_thw [n, 3] as the processors return
    them. `run(patches, idx, w, cos, sin, valid)` runs the encoder (a VisionEncoder, or a remote NeuronCore).
    Returns the token embeddings of all visuals, in order [sum(t*h*w) / 4, out_hidden_size]."""
    outs, r0 = [], 0
    for t, h, w in grid_thw.tolist():
        n = h * w
        b = next((b for b in buckets if b >= n), None)
        if b is None:
            raise ValueError(f"a {h}x{w}-patch frame is over the largest bucket {buckets[-1]}; lower max_pixels")
        idx, wts, cos, sin = frame_inputs(c, h, w)
        pad = b - n
        idx, wts = F.pad(idx, (0, 0, 0, pad)), F.pad(wts, (0, 0, 0, pad))
        cos, sin = F.pad(cos, (0, 0, 0, pad)), F.pad(sin, (0, 0, 0, pad))
        valid = (torch.arange(b) < n).float()
        for _ in range(t):
            px = F.pad(pixel_values[r0:r0 + n], (0, 0, 0, pad))
            outs.append(run(px, idx, wts, cos, sin, valid)[: n // c.spatial_merge_size ** 2].float())
            r0 += n
    return torch.cat(outs, 0)


# --------------------------------------------------------------------------------------------------- processors
def processors(model_dir, max_pixels: int = MAX_PIXELS):
    """The reference image and video processors of `transformers`, configured from the checkpoint's JSON (no remote
    code), with the pixel cap that keeps every frame within PATCH_BUCKETS. The video processor needs torchvision."""
    from transformers.models.qwen2_vl.image_processing_pil_qwen2_vl import Qwen2VLImageProcessorPil
    d = Path(model_dir)
    ic = json.loads((d / "preprocessor_config.json").read_text())
    image = Qwen2VLImageProcessorPil(
        size={"shortest_edge": ic["size"]["shortest_edge"], "longest_edge": min(ic["size"]["longest_edge"],
                                                                                  max_pixels)},
        patch_size=ic["patch_size"], temporal_patch_size=ic["temporal_patch_size"], merge_size=ic["merge_size"],
        image_mean=ic["image_mean"], image_std=ic["image_std"])
    video = None
    try:
        from transformers.models.qwen3_vl.video_processing_qwen3_vl import Qwen3VLVideoProcessor
        vc = json.loads((d / "video_preprocessor_config.json").read_text())
        video = Qwen3VLVideoProcessor(
            size={"shortest_edge": vc["size"]["shortest_edge"], "longest_edge": vc["size"]["longest_edge"]},
            patch_size=vc["patch_size"], temporal_patch_size=vc["temporal_patch_size"], merge_size=vc["merge_size"],
            image_mean=vc["image_mean"], image_std=vc["image_std"])
    except ImportError:  # no torchvision: images only
        pass
    return image, video


# ------------------------------------------------------------------------------------------------------ prompts
@dataclass
class Prompt:
    """A chat prompt with its visuals, ready for the language model."""
    ids: list                         # token ids, pads expanded
    rpos: torch.Tensor                # [3, 1, T] M-RoPE positions
    vmask: torch.Tensor               # [1, T] bool: image / video pad tokens
    pixel_values: list = field(default_factory=list)   # per visual: [t*h*w, C*T*P*P]
    grids: list = field(default_factory=list)          # per visual: [t, h, w]
    features: Optional[torch.Tensor] = None             # vision encoder outputs, set by `encode_prompt`

    @property
    def visual(self):
        return (self.vmask, self.features) if self.features is not None and self.vmask.any() else None


def _token_types(ids, image_id, video_id):
    return [1 if i == image_id else 2 if i == video_id else 0 for i in ids]


def rope_positions(ids, types, grids, merge: int):
    """M-RoPE positions [3, 1, T] of one sequence, as the reference's get_rope_index: text tokens count up on all
    axes; a run of image / video pad tokens (one run per image or per video frame pair) takes (start, start + row,
    start + column), and the next token continues at the largest position + 1. `grids` gives (h, w) per run."""
    pos, cur, i, g = [], 0, 0, iter(grids)
    while i < len(ids):
        j = i
        while j < len(ids) and types[j] == types[i]:
            j += 1
        if types[i] == 0:
            pos.append(torch.arange(cur, cur + j - i).expand(3, -1))
            cur += j - i
        else:
            h, w = (v // merge for v in next(g))
            if h * w != j - i:
                raise ValueError(f"a visual run of {j - i} tokens does not match its {h}x{w} grid")
            hh, ww = torch.meshgrid(torch.arange(h), torch.arange(w), indexing="ij")
            p = torch.stack([torch.zeros(h * w, dtype=torch.long), hh.flatten(), ww.flatten()]) + cur
            pos.append(p)
            cur = int(p.max()) + 1
        i = j
    return torch.cat(pos, 1)[:, None]


def _timestamps(indices, fps: float, merge: int):
    idx = list(indices)
    if len(idx) % merge:
        idx += [idx[-1]] * (merge - len(idx) % merge)
    ts = [k / fps for k in idx]
    return [(ts[k] + ts[k + merge - 1]) / 2 for k in range(0, len(ts), merge)]


def build_prompt(tok, messages, images=(), videos=(), image_proc=None, video_proc=None, video_fps=None,
                 merge: int = 2, enable_thinking: bool = False, video_kwargs=None) -> Prompt:
    """Chat messages whose content lists may hold {"type": "image"} / {"type": "video"} parts, with the images (PIL)
    and videos (arrays [frames, H, W, 3]) in order of appearance. video_fps: the frame rate of each video's frames
    (else the processor's metadata, else 24, as the reference processor); video_kwargs go to the video processor
    (e.g. do_sample_frames=False to keep every given frame). Returns a Prompt with pads expanded and positions
    computed."""
    image_id = tok.convert_tokens_to_ids("<|image_pad|>")
    video_id = tok.convert_tokens_to_ids("<|video_pad|>")
    vs_id = tok.convert_tokens_to_ids("<|vision_start|>")
    ve_id = tok.convert_tokens_to_ids("<|vision_end|>")
    ids = tok.apply_chat_template(messages, add_generation_prompt=True, tokenize=True,
                                  enable_thinking=enable_thinking)
    ids = list(ids["input_ids"] if hasattr(ids, "keys") else ids)
    pix, grids, run_grids = [], [], []
    im = image_proc(images=list(images), return_tensors="pt") if images else None
    vd = None
    if videos:
        if video_proc is None:
            raise ValueError("video needs the video processor (torchvision)")
        vd = video_proc(videos=list(videos), return_tensors="pt", return_metadata=True, **(video_kwargs or {}))
    out, ii, vi, r_im, r_vd = [], 0, 0, 0, 0
    for t in ids:
        if t == image_id:
            g = im["image_grid_thw"][ii].tolist()
            n = g[0] * g[1] * g[2]
            pix.append(im["pixel_values"][r_im:r_im + n])
            grids.append(g)
            run_grids.append(g[1:])
            r_im += n
            ii += 1
            out += [image_id] * (n // merge ** 2)
        elif t == video_id:
            g = vd["video_grid_thw"][vi].tolist()
            n = g[0] * g[1] * g[2]
            pix.append(vd["pixel_values_videos"][r_vd:r_vd + n])
            grids.append(g)
            r_vd += n
            meta = vd["video_metadata"][vi] if "video_metadata" in vd else None
            fps = (video_fps[vi] if video_fps else None) or (getattr(meta, "fps", None) if meta else None) or 24
            frames = getattr(meta, "frames_indices", None) if meta is not None else None
            frames = list(range(g[0] * 2)) if frames is None else list(frames)
            per = g[1] * g[2] // merge ** 2
            for ts in _timestamps(frames, fps, video_proc.temporal_patch_size)[: g[0]]:
                out += tok.encode(f"<{ts:.1f} seconds>", add_special_tokens=False)
                out += [vs_id] + [video_id] * per + [ve_id]
                run_grids.append(g[1:])
            vi += 1
        else:
            out.append(t)
    types = _token_types(out, image_id, video_id)
    rpos = rope_positions(out, types, run_grids, merge)
    vmask = torch.tensor([[ty != 0 for ty in types]])
    return Prompt(out, rpos, vmask, pix, grids)


def item_prompt(tok, it: dict, base, image_proc, video_proc, merge: int = 2) -> Prompt:
    """A prompts-jsonl item {"prompt", "images": [paths], "video": {"frames": a directory of frame images, "fps"}}
    (paths relative to `base`) as a Prompt: the images, then the video, then the text in one user message."""
    import numpy as np
    from PIL import Image
    base = Path(base)
    images = [Image.open(base / p).convert("RGB") for p in it.get("images", [])]
    videos, fps = [], []
    if it.get("video"):
        frames = sorted((base / it["video"]["frames"]).glob("*.png"))
        videos.append(np.stack([np.asarray(Image.open(f).convert("RGB")) for f in frames]))
        fps.append(it["video"].get("fps"))
    content = [{"type": "image"}] * len(images) + [{"type": "video"}] * len(videos)
    msgs = [{"role": "user", "content": content + [{"type": "text", "text": it["prompt"]}]}]
    return build_prompt(tok, msgs, images, videos, image_proc, video_proc, video_fps=fps, merge=merge,
                        video_kwargs={"do_sample_frames": False})


def continued(p: Prompt, n: int):
    """(rpos, visual) of the prompt followed by n text tokens (e.g. its answer, for a one-shot re-check)."""
    rpos = torch.cat([p.rpos, p.rpos[..., -1:] + torch.arange(1, n + 1)], -1)
    vis = p.visual
    if vis is not None:
        vis = (torch.cat([vis[0], torch.zeros(1, n, dtype=torch.bool)], 1), vis[1])
    return rpos, vis


def encode_prompt(c: VisionConfig, run, prompt: Prompt, buckets=PATCH_BUCKETS) -> Prompt:
    if prompt.pixel_values:
        feats = [encode(c, run, p, torch.tensor([g]), buckets) for p, g in zip(prompt.pixel_values, prompt.grids)]
        prompt.features = torch.cat(feats, 0)
    return prompt


def load_encoder(model_dir, dtype=torch.float32) -> VisionEncoder:
    """The checkpoint's `model.visual.*` weights in a VisionEncoder."""
    import weights as wt
    d = Path(model_dir)
    c = VisionConfig.from_hf(json.loads((d / "config.json").read_text())["vision_config"])
    enc = VisionEncoder(c)
    enc.load_state_dict(wt.Weights(d).prefix("model.visual.", skip=()))
    return enc.to(dtype).eval()
