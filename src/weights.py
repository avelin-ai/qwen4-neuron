"""Checkpoint access for the port: safetensors by key, the n-gram (PLE) table as memory-mapped rows, one decoder layer
built from the checkpoint, and the tokenizer (data files only, no remote code).

The n-gram table of Qwen4-35B-A3B is 20.5B parameters (41 GB in bf16, 82 GB in fp32). It is never materialised: a
layer is built on the `meta` device, the table is replaced by memory-mapped rows, then every other tensor is loaded.
"""
from __future__ import annotations

import json
import struct
from pathlib import Path

import numpy as np
import torch
from safetensors import safe_open

import qwen4_neuron as qn

PREFIX = "model.language_model."
DTYPE = torch.float32  # dtype of the rows returned by MmapRows and of layers built by build_layer


class Weights:
    def __init__(self, model_dir: Path):
        self.dir = Path(model_dir)
        self.map = json.loads((self.dir / "model.safetensors.index.json").read_text())["weight_map"]
        self.handles = {}

    def get(self, key: str, dtype=torch.float32) -> torch.Tensor:
        f = self.map[key]
        if f not in self.handles:
            self.handles[f] = safe_open(str(self.dir / f), framework="pt")
        t = self.handles[f].get_tensor(key)
        return t.to(dtype) if t.is_floating_point() else t  # int64 hash constants must stay exact

    def prefix(self, pre: str, skip=("ngram_embedding.shard_",)):
        return {k[len(pre):]: self.get(k) for k in self.map if k.startswith(pre) and not any(s in k for s in skip)}


class MmapRows(torch.nn.Module):
    """nn.Embedding stand-in over the numbered row shards of the n-gram table, memory-mapped (bf16 -> DTYPE)."""

    def __init__(self, w: Weights, layer_prefix: str):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.zeros(1), requires_grad=False)  # device probe
        keys = sorted((k for k in w.map if k.startswith(layer_prefix) and "ngram_embedding.shard_" in k),
                      key=lambda k: int(k.split("shard_")[1].split(".")[0]))
        self.parts, self.starts, start = [], [], 0
        for k in keys:
            path = w.dir / w.map[k]
            with open(path, "rb") as fh:
                n = struct.unpack("<Q", fh.read(8))[0]
                meta = json.loads(fh.read(n))[k]
            assert meta["dtype"] == "BF16"
            rows, dim = meta["shape"]
            a, b = meta["data_offsets"]
            self.parts.append(np.memmap(path, dtype=np.uint16, mode="r", offset=8 + n + a, shape=(rows, dim)))
            self.starts.append(start)
            start += rows
        self.rows = start
        self.starts_np = np.array(self.starts)

    def forward(self, ids: torch.Tensor) -> torch.Tensor:
        flat = ids.reshape(-1).cpu().numpy()
        part = np.searchsorted(self.starts_np, flat, side="right") - 1
        out = np.empty((flat.size, self.parts[0].shape[1]), dtype=np.uint16)
        for p in np.unique(part):
            sel = part == p
            out[sel] = self.parts[p][flat[sel] - self.starts[p]]
        t = torch.from_numpy(out.view(np.int16)).view(torch.bfloat16).to(DTYPE)
        return t.view(*ids.shape, -1).to(ids.device)


def build_layer(our_cfg, i: int, w: Weights, capacity="auto"):
    """Decoder layer i of the port with checkpoint weights, in DTYPE; the n-gram table stays memory-mapped."""
    with torch.device("meta"):
        layer = qn.DecoderLayer(our_cfg, i)
    if layer.ple is not None:
        layer.ple.ngram_embedding = MmapRows(w, f"{PREFIX}layers.{i}.ple.ple_embedding.")
    layer = layer.to_empty(device="cpu").to(DTYPE)
    state = {k: (v.to(DTYPE) if v.is_floating_point() else v) for k, v in w.prefix(f"{PREFIX}layers.{i}.").items()}
    state = {k: v for k, v in qn.remap_checkpoint_keys({PREFIX + f"layers.{i}." + k: v for k, v in state.items()},
                                                        PREFIX + f"layers.{i}.").items()
             if not k.endswith("ngram_embedding.weight")}
    missing, unexpected = layer.load_state_dict(state, strict=False)
    bad = [m for m in missing if "ngram_embedding.weight" not in m]
    if bad or unexpected:
        raise RuntimeError(f"layer {i}: missing {bad} unexpected {unexpected}")
    layer.mlp.capacity = capacity
    return layer.eval()


def load_tokenizer(model_dir: str | Path):
    """The checkpoint's `tokenizer-compat/` (tokenizer.json + Jinja chat template): data only, no trust_remote_code."""
    from transformers import PreTrainedTokenizerFast

    compat = Path(model_dir) / "tokenizer-compat"
    cfg = json.loads((compat / "tokenizer_config.json").read_text())
    if "auto_map" in cfg:
        raise ValueError("tokenizer-compat asks for remote code; refusing")
    tok = PreTrainedTokenizerFast(tokenizer_file=str(compat / "tokenizer.json"),
                                  **{k: cfg[k] for k in ("eos_token", "pad_token", "bos_token", "unk_token")
                                     if cfg.get(k)})
    tok.chat_template = (compat / "chat_template.jinja").read_text()
    return tok


def build_mtp(our_cfg, w: Weights):
    """The MTP head (checkpoint prefix `mtp.`) in DTYPE."""
    with torch.device("meta"):
        m = qn.MTP(our_cfg)
    m = m.to_empty(device="cpu").to(DTYPE)
    state = {k: (v.to(DTYPE) if v.is_floating_point() else v) for k, v in w.prefix("mtp.").items()}
    missing, unexpected = m.load_state_dict(state, strict=False)
    if missing or unexpected:
        raise RuntimeError(f"mtp: missing {missing} unexpected {unexpected}")
    m.layers[0].mlp.capacity = "auto"
    return m.eval()
