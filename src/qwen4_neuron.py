"""Qwen4-35B-A3B text model, written for XLA / AWS Neuron (Trainium, Inferentia2).

One forward pass over a prompt, no KV cache (generation: qwen4_generate, on NeuronCores: qwen4_device). Every shape is fixed by (batch, bucket length), there
is no data-dependent Python control flow, and nothing calls fla / triton / CUDA kernels, so the graph can be traced
by torch-xla and compiled by neuronx-cc. Parameter names match the Hugging Face checkpoint
(`Qwen/Qwen4-35B-A3B`, prefix `model.language_model.`), so the same safetensors load into both.

What differs from `transformers` (5.28.0.dev0, models/qwen4_moe) and why:
  * GatedDeltaNet: the chunked gated delta rule is the reference algorithm, but the unit-lower-triangular solve
    (`torch.linalg.solve_triangular`, no Neuron lowering) is replaced by a static block inverse (forward
    substitution in 16x16 blocks, 2x2 block inversion above); the chunk loop builds a list instead of writing into
    a preallocated tensor in place.
  * MoE: the reference loops over the experts that were hit (`nonzero`, data-dependent). Here tokens are dispatched
    into a static [experts, capacity, hidden] buffer by a one-hot cumsum, the experts run as two batched matmuls,
    and results are gathered back. `capacity=None` means capacity = tokens, which can never drop a token.
  * n-gram (PLE) ids: int64 hashing with wrap-around multiplications; Neuron computes in int32. The ids are a pure
    function of the token ids, so they are computed on the host (`ngram_ids`) and fed to the device as int32.
  * Attention: dense, with an explicit mask. For prompts no longer than `indexer_budget` (2 048) the QSA indexer
    selects every earlier token, so dense causal attention is the same computation; `attention="indexed"` keeps the
    indexer for longer prompts: by default through index lists gathered per block of 64 queries
    (`QSAIndexer.impl = "gather"`, memory linear in the length, 2026-12-15); `impl = "mask"` is the [B, T, T] mask
    used first (same result, quadratic memory). `attention="noncausal"` is a
    block-bidirectional mask (a prefix block attends within itself) on the full-attention layers (GatedDeltaNet
    layers stay causal); optional, off by default.
  * Padding is on the right (batches are bucketed by length), the reference pads on the left. Right padding never
    changes a valid token's output: every layer is causal in the token axis except the masked attention.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Optional

import torch
import torch.nn.functional as F
from torch import nn


# ----------------------------------------------------------------------------------------------------------- config
@dataclass
class Qwen4TextConfig:
    vocab_size: int = 248320
    hidden_size: int = 2048
    num_hidden_layers: int = 40
    layer_types: list = field(default_factory=list)
    rms_norm_eps: float = 1e-6
    hidden_act: str = "silu"
    # full attention
    num_attention_heads: int = 16
    num_key_value_heads: int = 2
    head_dim: int = 256
    rope_theta: float = 1e7
    partial_rotary_factor: float = 0.25
    mrope_section: tuple = (11, 11, 10)
    indexer_budget: int = 2048
    indexer_compress_ratio: int = 4
    indexer_head_dim: int = 128
    indexer_n_heads: int = 4
    indexer_kv_heads: int = 1
    # GatedDeltaNet
    linear_conv_kernel_dim: int = 4
    linear_key_head_dim: int = 128
    linear_num_key_heads: int = 16
    linear_num_value_heads: int = 32
    linear_value_head_dim: int = 128
    output_gate_type: str = "sigmoid"
    # MoE
    num_experts: int = 256
    num_experts_per_tok: int = 8
    moe_intermediate_size: int = 512
    shared_expert_intermediate_size: int = 512
    norm_topk_prob: bool = True
    # hyper-connections
    hc_count: int = 4
    hc_lowrank: int = 256
    # PLE / n-gram
    ple_layer_ids: list = field(default_factory=lambda: [2])
    ple_embed_dim: int = 2048
    ple_conv_kernel_size: int = 4
    ngram_size: int = 3
    heads_per_ngram: int = 8
    ngram_vocab_size_base: int = 10_000_000
    make_ngram_vocab_size_divisible_by: int = 512
    seed: int = 1234
    eos_token_id: int = 248044

    @classmethod
    def from_hf(cls, text_config) -> "Qwen4TextConfig":
        """From a `Qwen4MoeTextConfig` or its dict (the `text_config` block of config.json)."""
        d = text_config if isinstance(text_config, dict) else text_config.to_dict()
        rope = d.get("rope_parameters") or {}
        kw = {k: d[k] for k in cls.__dataclass_fields__ if k in d}
        kw["rope_theta"] = rope.get("rope_theta", d.get("rope_theta", cls.rope_theta))
        kw["partial_rotary_factor"] = rope.get("partial_rotary_factor", d.get("partial_rotary_factor", 0.25))
        kw["mrope_section"] = tuple(rope.get("mrope_section", cls.mrope_section))
        eos = d.get("eos_token_id", cls.eos_token_id)
        kw["eos_token_id"] = eos[0] if isinstance(eos, list) else eos
        return cls(**kw)


ACT = {"silu": F.silu, "sigmoid": torch.sigmoid}


# ------------------------------------------------------------------------------------------------------------ norms
class RMSNorm(nn.Module):
    """Qwen4 RMSNorm: (x / rms(x)) * (1 + w) in fp32, optionally per group of `group_size` channels."""

    def __init__(self, hidden_size: int, group_size: Optional[int] = None, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.zeros(hidden_size))
        self.group_size, self.eps = group_size, eps

    def forward(self, x):
        h = x.float()
        if self.group_size is not None:
            h = h.reshape(*h.shape[:-1], -1, self.group_size)
        h = h * torch.rsqrt(h.pow(2).mean(-1, keepdim=True) + self.eps)
        if self.group_size is not None:
            h = h.flatten(-2)
        return (h * (1.0 + self.weight.float())).type_as(x)


class RMSNormGated(nn.Module):
    def __init__(self, hidden_size: int, eps: float, activation: str):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(hidden_size))
        self.eps, self.act = eps, ACT[activation]

    def forward(self, x, gate):
        dt = x.dtype
        h = x.float()
        h = h * torch.rsqrt(h.pow(2).mean(-1, keepdim=True) + self.eps)
        h = self.weight * h.to(dt)
        return (h * self.act(gate.float())).to(dt)


def causal_depthwise_conv(x, weight, dilation: int = 1, activation=None):
    """x [B, C, T], weight [C, K] -> [B, C, T]; left padding only, so position t sees t-(K-1)*dilation .. t."""
    k = weight.shape[-1]
    out = F.conv1d(F.pad(x.to(weight.dtype), ((k - 1) * dilation, 0)), weight.unsqueeze(1), groups=x.shape[1],
                   dilation=dilation)
    if activation is not None:
        out = ACT[activation](out)
    return out.to(x.dtype)


def repeat_heads(x: torch.Tensor, r: int, dim: int) -> torch.Tensor:
    """`x.repeat_interleave(r, dim)` as unbind + stack (same values, same order).

    With torch-neuronx 2.14.3.1 the compiled backward of chunk_gated_delta_rule gives wrong q/k gradients when the
    key heads are repeated with repeat_interleave, expand + reshape or a 0/1 matmul (the forward is exact, and so is
    each repeat alone); repeating by unbind + stack gives gradients equal to the CPU. See README, pitfall 6, and
    tests/repro_gdn_grad_device.py.
    """
    if r == 1:
        return x
    return torch.stack([p for p in torch.unbind(x, dim) for _ in range(r)], dim)


# ------------------------------------------------------------------------------------------------------ GatedDeltaNet
def _forward_substitution_inverse(m: torch.Tensor) -> torch.Tensor:
    """Inverse of a unit lower-triangular [..., n, n] (n small) row by row: x_i = e_i - sum_{j<i} m_ij x_j."""
    n = m.shape[-1]
    eye = torch.eye(n, dtype=m.dtype, device=m.device).expand(m.shape)
    rows = [eye[..., 0, :]]
    for i in range(1, n):
        prev = torch.stack(rows, dim=-2)                                   # [..., i, n]
        rows.append(eye[..., i, :] - (m[..., i, :i].unsqueeze(-1) * prev).sum(-2))
    return torch.stack(rows, dim=-2)


def _block_inverse(m: torch.Tensor, base: int) -> torch.Tensor:
    """[[A, 0], [C, D]]^-1 = [[A^-1, 0], [-D^-1 C A^-1, D^-1]], recursively; only products of bounded inverses,
    so it is as stable as a triangular solve."""
    n = m.shape[-1]
    if n <= base:
        return _forward_substitution_inverse(m)
    h = n // 2
    diag = _block_inverse(torch.stack([m[..., :h, :h], m[..., h:, h:]], dim=0), base)  # both halves in one call
    ai, di = diag[0], diag[1]
    lower = -(di @ m[..., h:, :h] @ ai)
    top = torch.cat([ai, torch.zeros_like(ai)], dim=-1)
    bottom = torch.cat([lower, di], dim=-1)
    return torch.cat([top, bottom], dim=-2)


def unit_lower_inverse(a: torch.Tensor, base: int = 16) -> torch.Tensor:
    """Inverse of I + tril(a, -1) for [..., C, C] (C a power of two times `base`), without a triangular solve.

    Neuron has no lowering for `torch.linalg.solve_triangular`. A first version used the exact nilpotent product
    (I+N)(I+N^2)...(I+N^32); it is exact in real arithmetic but its intermediate powers explode on the strongly
    correlated keys of the real model (relative error 7 at key correlation 0.5, 4e9 at 0.9; NaN on 700-token
    prompts). This one: row-by-row forward substitution inside 16x16 blocks, then 2x2 block
    inversion upwards — static shapes, stable.
    """
    c = a.shape[-1]
    eye = torch.eye(c, dtype=a.dtype, device=a.device)
    return _block_inverse(eye + torch.tril(a, -1), base)


def l2norm(x, eps: float = 1e-6):
    return x * torch.rsqrt((x * x).sum(-1, keepdim=True) + eps)


def chunk_gated_delta_rule(q, k, v, g, beta, chunk_size: int = 64, initial_state=None, return_state: bool = False):
    """Same algorithm and fp32 math as `transformers` `torch_chunk_gated_delta_rule`, with a static inverse and an
    unrolled chunk loop. q, k [B, T, Hk, Dk]; v [B, T, Hv, Dv]; g, beta [B, T, Hv]. `initial_state` /
    `return_state` (fp32 [B, Hv, Dk, Dv]) are for generation (qwen4_generate); the one-shot forward uses neither.
    The returned state is exact only for unpadded rows: padding positions still decay it."""
    dt = q.dtype
    b, t, hk, _ = k.shape
    hv = v.shape[2]
    if hk != hv:
        q = repeat_heads(q, hv // hk, 2)
        k = repeat_heads(k, hv // hk, 2)
    q, k, v, beta, g = (x.transpose(1, 2).float().contiguous() for x in (q, k, v, beta, g))
    q, k = l2norm(q), l2norm(k)
    q = q * q.shape[-1] ** -0.5

    pad = (chunk_size - t % chunk_size) % chunk_size
    q, k, v = (F.pad(x, (0, 0, 0, pad)) for x in (q, k, v))
    beta, g = (F.pad(x, (0, pad)) for x in (beta, g))
    n_chunks = (t + pad) // chunk_size

    v_beta = v * beta.unsqueeze(-1)
    k_beta = k * beta.unsqueeze(-1)
    q, k, k_beta, v_beta = (x.reshape(b, hv, n_chunks, chunk_size, x.shape[-1]) for x in (q, k, k_beta, v_beta))
    g = g.reshape(b, hv, n_chunks, chunk_size)

    upper = torch.ones(chunk_size, chunk_size, dtype=torch.bool, device=q.device).triu(1)
    cum = g.cumsum(-1)
    pair = (cum.unsqueeze(-1) - cum.unsqueeze(-2)).masked_fill(upper, float("-inf")).exp()
    ut = (k_beta @ k.transpose(-1, -2)) * pair
    intra = (q @ k.transpose(-1, -2)) * pair
    decayed_k_beta = k_beta * cum.exp().unsqueeze(-1)

    inv = unit_lower_inverse(ut)
    new_v = inv @ v_beta
    k_cum = inv @ decayed_k_beta

    q = q * cum.exp().unsqueeze(-1)
    k = k * (cum[..., -1:] - cum).exp().unsqueeze(-1)
    chunk_decay = cum[..., -1].exp()[..., None, None]

    if initial_state is None:
        state = torch.zeros(b, hv, q.shape[-1], v.shape[-1], dtype=torch.float32, device=q.device)
    else:
        state = initial_state.float()
    outs = []
    for i in range(n_chunks):
        v_new = new_v[:, :, i] - k_cum[:, :, i] @ state
        outs.append(q[:, :, i] @ state + intra[:, :, i] @ v_new)
        state = state * chunk_decay[:, :, i] + k[:, :, i].transpose(-1, -2) @ v_new
    out = torch.stack(outs, dim=2).reshape(b, hv, -1, v.shape[-1])[:, :, :t]
    out = out.transpose(1, 2).contiguous().to(dt)
    return (out, state) if return_state else out


class GatedDeltaNet(nn.Module):
    def __init__(self, c: Qwen4TextConfig):
        super().__init__()
        self.c = c
        self.key_dim = c.linear_key_head_dim * c.linear_num_key_heads
        self.value_dim = c.linear_value_head_dim * c.linear_num_value_heads
        conv_dim = 2 * self.key_dim + self.value_dim
        self.conv1d = nn.Conv1d(conv_dim, conv_dim, c.linear_conv_kernel_dim, groups=conv_dim, bias=False,
                                padding=c.linear_conv_kernel_dim - 1)
        self.dt_bias = nn.Parameter(torch.ones(c.linear_num_value_heads))
        self.A_log = nn.Parameter(torch.zeros(c.linear_num_value_heads))
        self.norm = RMSNormGated(c.linear_value_head_dim, c.rms_norm_eps, c.output_gate_type or c.hidden_act)
        self.out_proj = nn.Linear(self.value_dim, c.hidden_size, bias=False)
        self.in_proj_qkv = nn.Linear(c.hidden_size, conv_dim, bias=False)
        self.in_proj_z = nn.Linear(c.hidden_size, self.value_dim, bias=False)
        self.in_proj_b = nn.Linear(c.hidden_size, c.linear_num_value_heads, bias=False)
        self.in_proj_a = nn.Linear(c.hidden_size, c.linear_num_value_heads, bias=False)

    def forward(self, x, valid):
        c = self.c
        b, t, _ = x.shape
        x = (x * valid[:, :, None]).to(x.dtype)
        qkv = causal_depthwise_conv(self.in_proj_qkv(x).transpose(1, 2), self.conv1d.weight.squeeze(1),
                                    activation=c.hidden_act).transpose(1, 2)
        q, k, v = torch.split(qkv, [self.key_dim, self.key_dim, self.value_dim], dim=-1)
        q = q.reshape(b, t, -1, c.linear_key_head_dim)
        k = k.reshape(b, t, -1, c.linear_key_head_dim)
        v = v.reshape(b, t, -1, c.linear_value_head_dim)
        z = self.in_proj_z(x).reshape(b, t, -1, c.linear_value_head_dim)
        beta = self.in_proj_b(x).sigmoid()
        g = -self.A_log.float().exp() * F.softplus(self.in_proj_a(x).float() + self.dt_bias)
        o = chunk_gated_delta_rule(q, k, v, g, beta)
        o = self.norm(o.reshape(-1, c.linear_value_head_dim), z.reshape(-1, c.linear_value_head_dim))
        return self.out_proj(o.reshape(b, t, -1))


# ------------------------------------------------------------------------------------------------------------- MoE
class MLP(nn.Module):
    def __init__(self, c: Qwen4TextConfig, inter: int):
        super().__init__()
        self.gate_proj = nn.Linear(c.hidden_size, inter, bias=False)
        self.up_proj = nn.Linear(c.hidden_size, inter, bias=False)
        self.down_proj = nn.Linear(inter, c.hidden_size, bias=False)

    def forward(self, x):
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class Router(nn.Module):
    def __init__(self, c: Qwen4TextConfig):
        super().__init__()
        self.c = c
        self.weight = nn.Parameter(torch.zeros(c.num_experts, c.hidden_size))

    fp32 = True  # router logits in fp32 whatever the model dtype (deliberate deviation from transformers, see below)

    def forward(self, x):
        # transformers computes the logits in the model dtype; in bf16 that changes the top-8 of 19-27% of tokens per
        # layer of Qwen4 (256 experts, near-tied scores) against fp32, vs ~1% with fp32 logits.
        # Costs one [T, 2048] x [2048, 256] matmul in fp32 per layer.
        logits = F.linear(x.float(), self.weight.float()) if self.fp32 else F.linear(x, self.weight)
        probs = torch.softmax(logits, dim=-1, dtype=torch.float)
        forced = getattr(self, "forced_idx", None)  # layer-wise checks against the reference: force its expert choice
        if forced is not None:
            idx = forced
            top = probs.gather(-1, idx)
        else:
            top, idx = torch.topk(probs, self.c.num_experts_per_tok, dim=-1)
        if not torch.compiler.is_compiling():
            self.last_idx = idx
        if self.c.norm_topk_prob:
            top = top / top.sum(-1, keepdim=True)
        return logits, top.to(x.dtype), idx


class Experts(nn.Module):
    def __init__(self, c: Qwen4TextConfig):
        super().__init__()
        self.c = c
        self.gate_up_proj = nn.Parameter(torch.empty(c.num_experts, 2 * c.moe_intermediate_size, c.hidden_size))
        self.down_proj = nn.Parameter(torch.empty(c.num_experts, c.hidden_size, c.moe_intermediate_size))

    # largest expert buffer [E/G, capacity, H] built at once; above it the experts run in G sequential groups
    # (a 4 GB buffer overflowed neuronx-cc's 32-bit addressing, NCC_IBIR243, 2026-12-15)
    group_bytes = 512 * 2 ** 20
    # assignments (tokens x top-k) at or below which the experts' weights are gathered per assignment (0 = never;
    # the device generation sets 64)
    gather_below = 0
    # "capacity": [E, capacity, H] buffer (first version); "blocks": assignments grouped by expert into blocks of `block` rows,
    # each block multiplied by its own expert's weights (static size N*K + E*(block-1), no capacity, no host sync)
    dispatch = "capacity"
    block = 64
    blocks_per_call = 64

    def _blocks(self, x, flat, onehot, weights, act):
        """Block-sparse dispatch (as in MegaBlocks): every expert's assignments are padded to a multiple of `block` and
        laid out one expert after another; block j belongs to one expert, so a batched matmul over blocks with
        gathered per-block weights does exactly the routed work plus at most block-1 padding rows per expert.
        On trn/inf2 the capacity buffer was sized by the busiest expert: at 2048 tokens 8-16x the routed rows plus a
        host sync per layer, ~75% of the prefill time (2026-12-16 profile)."""
        n, h = x.shape
        e, kk, bs = self.c.num_experts, flat.shape[0] // n, self.block
        a = flat.shape[0]
        count = onehot.sum(0)                                                 # [E] routed rows per expert
        rank = (onehot.cumsum(0) * onehot).sum(-1) - 1                       # row within its expert
        padded = (count + bs - 1) // bs * bs
        end = padded.cumsum(0)
        start = end - padded
        nb = (a + e * (bs - 1) + bs - 1) // bs                               # static number of blocks,
        nb = (nb + self.blocks_per_call - 1) // self.blocks_per_call * self.blocks_per_call  # whole calls (no eager pad)
        rows = nb * bs
        keep = rank >= 0 if act is None else (rank >= 0) & act
        slot = torch.where(keep, start[flat] + rank, torch.full_like(flat, rows))
        src = x.unsqueeze(1).expand(n, kk, h).reshape(a, h)
        buf = torch.zeros(rows + 1, h, dtype=x.dtype, device=x.device).index_add(0, slot, src)[:rows]
        bstart = torch.arange(nb, device=x.device) * bs
        blk_e = (end[None, :] <= bstart[:, None]).sum(-1).clamp_max(e - 1)  # expert of each block (unused -> zeros)
        out = _block_experts(buf.view(nb, bs, h), blk_e, self.gate_up_proj, self.down_proj, self.blocks_per_call)
        out = torch.cat([out.reshape(rows, h), out.new_zeros(1, h)], 0)
        wk = weights.reshape(-1) * keep.to(weights.dtype)
        y = out[slot] * wk[:, None].to(out.dtype)
        return y.view(n, kk, h).sum(1).to(x.dtype), torch.zeros((), dtype=torch.long, device=x.device)

    def forward(self, x, weights, idx, capacity: Optional[int] = None, active=None):
        """x [N, H]; weights, idx [N, K]; active [N] bool or None (padding = False: dispatched nowhere, output 0).
        Static dispatch into [E, capacity, H]; returns (y [N, H], dropped assignments of active tokens)."""
        n, h = x.shape
        e, kk = self.c.num_experts, idx.shape[-1]
        flat = idx.reshape(-1)                                              # [N*K], expert of each assignment
        act = None if active is None else active.reshape(n, 1).expand(n, kk).reshape(-1)
        if n * kk <= self.gather_below:
            # few tokens (a decode step): gather the chosen experts' weights and run one small matmul per assignment,
            # instead of a [E, capacity, H] buffer that is >=64/K x the work and reads every expert (device
            # generation, 2026-12-16). Same math; no capacity, nothing dropped.
            wk = weights.reshape(-1, 1).to(x.dtype)
            if act is not None:
                wk = wk * act.to(wk.dtype)[:, None]
            src = x.unsqueeze(1).expand(n, kk, h).reshape(n * kk, 1, h)
            gate, up = torch.bmm(src, self.gate_up_proj[flat].transpose(1, 2)).chunk(2, dim=-1)
            out = torch.bmm(F.silu(gate) * up, self.down_proj[flat].transpose(1, 2))[:, 0]  # [N*K, H]
            return (out * wk).view(n, kk, h).sum(1).to(x.dtype), torch.zeros((), dtype=torch.long, device=x.device)
        onehot = F.one_hot(flat, e).to(torch.int32)                         # [N*K, E]
        if act is not None:
            # padding tokens are identical, so they all pick the same experts and would blow up the capacity
            onehot = onehot * act.to(torch.int32)[:, None]
        if self.dispatch == "blocks":
            return self._blocks(x, flat, onehot, weights, act)
        if capacity == "auto":  # CPU testing only: the busiest expert's load (data-dependent, never on device)
            capacity = max(int(onehot.sum(0).max()), 1)
        if capacity == "host":
            # Device inference: read the busiest expert's load back to the host (a graph break) and round it up a
            # power-of-two ladder, so the expert graph is compiled for a handful of static capacities and never drops
            # a token. capacity=None (= tokens) is exact too, but its [E, N, H] buffer is E/K = 32x the real work and
            # does not fit a NeuronCore at N = 2048 (2026-12-15, trn1).
            load = int(onehot.sum(0).max())
            capacity = 64
            while capacity < load:
                capacity *= 2
        cap = n if capacity is None else min(capacity, n)
        rank = (onehot.cumsum(0) * onehot).sum(-1) - 1                      # position within its expert
        keep = rank < cap
        if act is not None:
            keep = keep & act
        groups = 1
        while groups < e and (e // groups) * cap * h * x.element_size() > self.group_bytes:
            groups *= 2
        eg = e // groups
        src = x.unsqueeze(1).expand(n, kk, h).reshape(n * kk, h)
        wk = weights.reshape(-1)
        if groups == 1:  # the common case, op for op as in the version whose NEFFs are cached (2026-12-15)
            local = flat - 0 * eg
            slot = torch.where(keep, local * cap + rank, torch.full_like(flat, eg * cap))
            buf = torch.zeros(eg * cap + 1, h, dtype=x.dtype, device=x.device).index_add(0, slot, src)
            hbuf = buf[: eg * cap].view(eg, cap, h)
            gu = self.gate_up_proj[0:eg]
            dn = self.down_proj[0:eg]
            gate, up = torch.bmm(hbuf, gu.transpose(1, 2)).chunk(2, dim=-1)
            out = torch.bmm(F.silu(gate) * up, dn.transpose(1, 2))          # [E, cap, H]
            out = torch.cat([out.reshape(eg * cap, h), out.new_zeros(1, h)], dim=0)
            y = out[slot] * (wk * keep.to(wk.dtype))[:, None]
            dropped = (~keep).sum() if act is None else (act & ~keep).sum()
            return y.view(n, kk, h).sum(1).to(x.dtype), dropped
        y = _experts_grouped(src, flat, rank, keep, wk, self.gate_up_proj, self.down_proj, groups, eg, cap)
        dropped = (~keep).sum() if act is None else (act & ~keep).sum()
        return y.view(n, kk, h).sum(1).to(x.dtype), dropped


def _expert_group(y, src, flat, rank, keep, wk, off, gu, dn, eg: int, cap: int):
    """(y or 0) + the outputs of experts gu/dn [eg, ...] (global ids off .. off+eg-1) for their assignments."""
    h = src.shape[-1]
    local = flat - off
    inside = keep & (local >= 0) & (local < eg)
    slot = torch.where(inside, local * cap + rank, torch.full_like(flat, eg * cap))
    buf = torch.zeros(eg * cap + 1, h, dtype=src.dtype, device=src.device).index_add(0, slot, src)
    hbuf = buf[: eg * cap].view(eg, cap, h)
    gate, up = torch.bmm(hbuf, gu.transpose(1, 2)).chunk(2, dim=-1)
    out = torch.bmm(F.silu(gate) * up, dn.transpose(1, 2))                  # [eg, cap, H]
    out = torch.cat([out.reshape(eg * cap, h), out.new_zeros(1, h)], dim=0)
    part = out[slot] * (wk * inside.to(wk.dtype))[:, None]
    return part if y is None else y + part


_GROUP_FN: dict = {}
_BLOCK_FN: dict = {}


def _block_group(xb, blk_e, gate_up, down):
    gate, up = torch.bmm(xb, gate_up[blk_e].transpose(1, 2)).chunk(2, dim=-1)
    return torch.bmm(F.silu(gate) * up, down[blk_e].transpose(1, 2))


@torch.compiler.disable
def _block_experts(xb, blk_e, gate_up, down, per_call: int):
    """xb [NB, B, H] -> [NB, B, H], `per_call` blocks per call of one compiled graph (bounded gathered-weight
    buffers: per_call x 6 MB in bf16); NB is a multiple of per_call (no eager ops on the device)."""
    fn = _block_group
    if xb.device.type != "cpu":
        fn = _BLOCK_FN.get(xb.device.type)
        if fn is None:
            fn = _BLOCK_FN[xb.device.type] = torch.compile(_block_group, backend="neuron", dynamic=False)
    assert xb.shape[0] % per_call == 0
    return torch.cat([fn(xb[i:i + per_call], blk_e[i:i + per_call], gate_up, down)
                      for i in range(0, xb.shape[0], per_call)], 0)


@torch.compiler.disable
def _experts_grouped(src, flat, rank, keep, wk, gate_up, down, groups: int, eg: int, cap: int):
    """Experts in `groups` sequential calls of one compiled graph (same shapes, the group offset is a tensor input,
    so the compiler builds it once). Outside Dynamo on purpose: a graph break inside the loop made Dynamo run the
    whole loop op by op, and eager index_add fails on trn1 (out-of-bound embedding update, 2026-12-15). In a single
    graph neuronx-cc kept every group's buffers alive at once (19.1 GB > 16 GB HBM at capacity 2048, NCC_EOOM001)."""
    fn = _expert_group
    if src.device.type != "cpu":
        fn = _GROUP_FN.get(src.device.type)
        if fn is None:
            fn = _GROUP_FN[src.device.type] = torch.compile(_expert_group, backend="neuron", dynamic=False)
    y = None
    for g in range(groups):
        off = torch.tensor(g * eg, dtype=flat.dtype).to(src.device)
        y = fn(y, src, flat, rank, keep, wk, off, gate_up[g * eg:(g + 1) * eg], down[g * eg:(g + 1) * eg], eg, cap)
    return y


class SparseMoeBlock(nn.Module):
    def __init__(self, c: Qwen4TextConfig):
        super().__init__()
        self.gate = Router(c)
        self.experts = Experts(c)
        self.shared_expert = MLP(c, c.shared_expert_intermediate_size)
        self.shared_expert_gate = nn.Linear(c.hidden_size, 1, bias=False)
        self.capacity = None  # None: tokens (never drops); int: static; "host": device inference; "auto": CPU tests
        self.last_dropped = None

    def forward(self, x, valid=None):
        b, t, h = x.shape
        flat = x.reshape(-1, h)
        _, w, idx = self.gate(flat)
        active = None if valid is None else valid.reshape(-1) > 0
        y, self.last_dropped = self.experts(flat, w, idx, self.capacity, active)
        y = y + torch.sigmoid(self.shared_expert_gate(flat)) * self.shared_expert(flat)
        return y.reshape(b, t, h)


# -------------------------------------------------------------------------------------------------------- n-gram PLE
_MASK64 = (1 << 64) - 1
_GAMMA, _M1, _M2, _PRIME_1 = 0x9E3779B97F4A7C15, 0xBF58476D1CE4E5B9, 0x94D049BB133111EB, 10007


def _splitmix64(v: int) -> int:
    v = (v + _GAMMA) & _MASK64
    v = ((v ^ (v >> 30)) * _M1) & _MASK64
    v = ((v ^ (v >> 27)) * _M2) & _MASK64
    return (v ^ (v >> 31)) & _MASK64


def _is_prime(v: int) -> bool:
    if v < 2:
        return False
    if v % 2 == 0:
        return v == 2
    return all(v % d for d in range(3, math.isqrt(v) + 1, 2))


class NGramTables:
    """Host-side constants of one PLE layer's hashed n-gram embedding (same values as the reference buffers)."""

    def __init__(self, c: Qwen4TextConfig, ple_layer_index: int = 0):
        self.c = c
        self.n_heads = (c.ngram_size - 1) * c.heads_per_ngram
        sizes, offsets, total, prime = [], [], 0, c.ngram_vocab_size_base - 1
        # primes are consecutive across PLE layers: layer i uses primes after the first i * n_heads
        for _ in range(ple_layer_index * self.n_heads):
            prime += 1
            while not _is_prime(prime):
                prime += 1
        for _ in range(self.n_heads):
            prime += 1
            while not _is_prime(prime):
                prime += 1
            sizes.append(prime)
            offsets.append(total)
            total += prime
        self.sizes = torch.tensor(sizes, dtype=torch.long)
        self.offsets = torch.tensor(offsets, dtype=torch.long)
        self.total = total
        div = c.make_ngram_vocab_size_divisible_by
        self.padded_total = math.ceil(total / div) * div
        half = max(1, (((1 << 63) - 1) // max(c.vocab_size, 1)) // 2)
        base = c.seed + _PRIME_1 * ple_layer_index
        self.multipliers = torch.tensor(
            [2 * (_splitmix64((base + _GAMMA * (i + 1)) & _MASK64) % half) + 1 for i in range(c.ngram_size)],
            dtype=torch.long)


def ngram_ids(token_ids: torch.Tensor, valid: torch.Tensor, tables: NGramTables) -> torch.Tensor:
    """Host-side (CPU, int64) n-gram ids [B, T, n_heads] for prompts that start a fresh sequence. Padding tokens are
    replaced by EOS first, as the reference does with its padding mask. Values are < 2^31, so they ship as int32."""
    c = tables.c
    eos = c.eos_token_id
    ids = torch.where(valid.bool(), token_ids.long(), torch.full_like(token_ids.long(), eos))
    b, t = ids.shape
    ctx = c.ngram_size - 1
    hist = torch.cat([ids.new_full((b, ctx), eos), ids], dim=1)
    pos = torch.arange(hist.shape[1])
    eos_pos = torch.where(hist == eos, pos, -1)
    prev = torch.cat([eos_pos.new_full((b, 1), -1), torch.cummax(eos_pos, dim=1).values[:, :-1]], dim=1)
    in_seg = pos[None] - (prev + 1)
    shifted = []
    for s in range(c.ngram_size):
        src = pos - s
        g = hist.gather(1, src.clamp_min(0)[None].expand(b, -1))
        ok = (in_seg >= s) & (src[None] >= 0)
        shifted.append(torch.where(ok, g, torch.full_like(g, eos)))
    blocks = []
    for n in range(2, c.ngram_size + 1):
        lo = (n - 2) * c.heads_per_ngram
        mixed = shifted[0] * tables.multipliers[0]
        for p in range(1, n):
            mixed = torch.bitwise_xor(mixed, shifted[p] * tables.multipliers[p])
        sz = tables.sizes[lo: lo + c.heads_per_ngram].view(1, 1, -1)
        blocks.append(torch.remainder(mixed.unsqueeze(-1), sz) + tables.offsets[lo: lo + c.heads_per_ngram].view(1, 1, -1))
    out = torch.cat(blocks, dim=-1)[:, ctx:]
    assert int(out.max()) < 2 ** 31
    return out.to(torch.int32)


class PLELayer(nn.Module):
    def __init__(self, c: Qwen4TextConfig, ple_layer_index: int):
        super().__init__()
        self.c = c
        self.tables = NGramTables(c, ple_layer_index)
        hc = c.hidden_size * c.hc_count
        dim_per_head = c.ple_embed_dim // self.tables.n_heads
        self.ngram_embedding = nn.Embedding(self.tables.padded_total, dim_per_head)
        self.key_proj = nn.Linear(c.ple_embed_dim, hc, bias=False)
        self.value_proj = nn.Linear(c.ple_embed_dim, c.hidden_size, bias=False)
        self.norm_key = RMSNorm(hc, c.hidden_size, c.rms_norm_eps)
        self.norm_query = RMSNorm(hc, c.hidden_size, c.rms_norm_eps)
        self.norm_conv = RMSNorm(hc, c.hidden_size, c.rms_norm_eps)
        self.conv1d = nn.Conv1d(hc, hc, c.ple_conv_kernel_size, groups=hc, dilation=c.ngram_size, bias=False)

    def forward(self, x, ngram, valid):
        c = self.c
        # ngram: int ids [B, T, n_heads], or (device) the rows already gathered on the host [B, T, ple_embed_dim]
        emb = ngram if ngram.is_floating_point() else self.ngram_embedding(ngram.long()).flatten(-2)
        key = self.norm_key(self.key_proj(emb)).unflatten(-1, (c.hc_count, c.hidden_size))
        value = self.value_proj(emb)
        query = self.norm_query(x).unflatten(-1, (c.hc_count, c.hidden_size))
        gate = (key * query).sum(-1, keepdim=True) / math.sqrt(c.hidden_size)
        gate = gate.abs().clamp_min(1e-6).sqrt() * gate.sign()
        gv = torch.sigmoid(gate) * value.unsqueeze(-2)
        gv_normed = self.norm_conv(gv.flatten(-2))
        gv = gv.flatten(-2)
        m = valid[:, :, None]
        gv, gv_normed = (gv * m).to(gv.dtype), (gv_normed * m).to(gv_normed.dtype)
        conv = causal_depthwise_conv(gv_normed.transpose(1, 2), self.conv1d.weight.squeeze(1), c.ngram_size, "silu")
        return (gv + conv.transpose(1, 2)).to(x.dtype)


# ------------------------------------------------------------------------------------------------- hyper-connections
class GatedResidual(nn.Module):
    def __init__(self, c: Qwen4TextConfig, use_combine: bool = True):
        super().__init__()
        self.c = c
        hc = c.hc_count * c.hidden_size
        self.hc_norm = RMSNorm(hc, c.hidden_size, c.rms_norm_eps)
        self.input_mix_weight_down = nn.Linear(hc, c.hc_lowrank, bias=False)
        self.input_mix_weight_up = nn.Linear(c.hc_lowrank, hc, bias=False)
        self.block_inject_weight = nn.Linear(hc, c.hc_count, bias=False) if use_combine else None

    def forward(self, x):
        c = self.c
        xn = self.hc_norm(x)
        w = torch.sigmoid(self.input_mix_weight_up(F.silu(self.input_mix_weight_down(xn) / c.hc_count)))
        mixed = (w.unflatten(-1, (c.hc_count, c.hidden_size)) * xn.unflatten(-1, (c.hc_count, c.hidden_size))).mean(-2)
        if self.block_inject_weight is None:
            return mixed
        return mixed, x, 2 * torch.sigmoid(self.block_inject_weight(xn) / c.hc_count)


# -------------------------------------------------------------------------------------------------------- attention
def mrope_axes(c: Qwen4TextConfig):
    """Interleaved M-RoPE: which position axis (0 = time, 1 = height, 2 = width) drives each rotary frequency.
    Frequency j uses height when j % 3 == 1 and j < 3 * section[1], width when j % 3 == 2 and j < 3 * section[2],
    time otherwise (as the reference's recomposition_frequencies)."""
    n = int(c.head_dim * c.partial_rotary_factor) // 2
    j = torch.arange(n)
    ax = torch.zeros(n, dtype=torch.long)
    ax[(j % 3 == 1) & (j < 3 * c.mrope_section[1])] = 1
    ax[(j % 3 == 2) & (j < 3 * c.mrope_section[2])] = 2
    return ax


def rope_cos_sin(c: Qwen4TextConfig, positions: torch.Tensor, dtype):
    """M-RoPE cos / sin. positions [B, T] (text: the three axes are equal) or [3, B, T] (time, height, width; image
    and video tokens have different axes). Returns [B, T, rotary_dim]."""
    dim = int(c.head_dim * c.partial_rotary_factor)
    inv = 1.0 / (c.rope_theta ** (torch.arange(0, dim, 2, dtype=torch.float, device=positions.device) / dim))
    if positions.dim() == 2:
        f = positions.float()[..., None] * inv
    else:
        f3 = positions.float()[..., None] * inv                              # [3, B, T, dim/2]
        sel = F.one_hot(mrope_axes(c).to(positions.device), 3).to(f3.dtype)  # [dim/2, 3]
        f = torch.einsum("abtj,ja->btj", f3, sel)
    f = torch.cat([f, f], dim=-1)
    return f.cos().to(dtype), f.sin().to(dtype)


def _rotate_half(x):
    a, b = x.chunk(2, dim=-1)
    return torch.cat([-b, a], dim=-1)


def apply_rope(x, cos, sin):
    """x [..., D] with rotary on the first cos.shape[-1] channels; cos/sin broadcast to x[..., :r]."""
    r = cos.shape[-1]
    xr, xp = x[..., :r], x[..., r:]
    return torch.cat([xr * cos + _rotate_half(xr) * sin, xp], dim=-1)


def full_attention_mask(valid: torch.Tensor, mode: str, block_ids: Optional[torch.Tensor] = None):
    """Boolean [B, 1, T, T] (True = attend). causal: k <= q. noncausal: block-bidirectional, k in an
    earlier block or in the same block (prefix 0, suffix 1, padding -1). Padding keys are always masked; padding
    queries keep their own key so no softmax row is empty."""
    t = valid.shape[1]
    pos = torch.arange(t, device=valid.device)
    keyok = valid.bool()[:, None, :]
    if mode == "noncausal":
        if block_ids is None:
            raise ValueError("noncausal attention needs block_ids")
        bq, bk = block_ids[:, :, None], block_ids[:, None, :]
        allow = (bk <= bq) & (bk >= 0) & keyok
    else:
        allow = (pos[None, None, :] <= pos[None, :, None]) & keyok
    allow = allow | torch.eye(t, dtype=torch.bool, device=valid.device)[None]
    return allow[:, None]


class QSAIndexer(nn.Module):
    """QSA token selection, static form: a [B, T, T] mask instead of index lists. Valid for unpadded rows."""

    zero_ties = "index"  # "index": deterministic (port default) | "topk": as the reference, implementation-defined
    # "gather": index lists, memory linear in the length (default) | "mask": the [B, T, T] mask (first version)
    impl = "gather"

    def __init__(self, c: Qwen4TextConfig):
        super().__init__()
        self.c = c
        self.index_qk_proj = nn.Linear(c.hidden_size, (c.indexer_n_heads + c.indexer_kv_heads) * c.indexer_head_dim,
                                       bias=False)
        self.q_layernorm = RMSNorm(c.indexer_head_dim, eps=c.rms_norm_eps)
        self.k_layernorm = RMSNorm(c.indexer_head_dim, eps=c.rms_norm_eps)

    def forward(self, x, cos, sin):
        c = self.c
        b, t, _ = x.shape
        g = c.indexer_compress_ratio
        d = c.indexer_head_dim
        q, k = torch.split(self.index_qk_proj(x), [c.indexer_n_heads * d, c.indexer_kv_heads * d], dim=-1)
        q = apply_rope(self.q_layernorm(q.reshape(b, t, -1, d)), cos[:, :, None], sin[:, :, None])
        k = k.reshape(b, t, d)
        n_groups = (t + g - 1) // g
        pad = n_groups * g - t
        kg = F.pad(k, (0, 0, 0, pad)).reshape(b, n_groups, g, d)
        k = self.k_layernorm(kg.float().mean(2).to(k.dtype))
        first = torch.arange(n_groups, device=x.device) * g                   # first token of each group
        k = apply_rope(k, cos[:, first.clamp_max(t - 1)], sin[:, first.clamp_max(t - 1)])
        scores = torch.einsum("bqhd,bkd->bqhk", q.float(), k.float()).relu().sum(-2) / math.sqrt(d)  # [B, T, G]
        qpos = torch.arange(t, device=x.device)
        complete = ((qpos + 1) // g)[None, :, None]                         # complete groups visible to query
        cand = torch.arange(n_groups, device=x.device)[None, None, :]
        valid_g = cand < complete
        scores = scores.masked_fill(~valid_g, float("-inf"))
        kbud = min(c.indexer_budget // g, n_groups)
        # After the ReLU many groups score exactly 0. Among those ties the reference keeps whichever `torch.topk`
        # returns first, and that order is implementation-defined: it differs between CPU and NeuronCore and even with
        # the row length on the CPU (found on device: up to 30% error in every QSA layer past 2048 tokens, while the
        # other layers matched to 1e-6). The port fixes the rule: positive-score groups by top-k, then zero-score groups
        # by lowest index (earliest context first) until the budget is full. Same as the reference whenever fewer than
        # `kbud` groups are visible or all of the top `kbud` score above 0.
        top_v, top_i = torch.topk(scores, kbud, dim=-1)
        sel = torch.zeros_like(scores, dtype=torch.bool).scatter(-1, top_i, top_v > 0)        # positive picks
        if self.zero_ties == "index":
            zero = valid_g & (scores == 0)
            need = (kbud - sel.sum(-1, keepdim=True)).clamp_min(0)
            sel = sel | (zero & (zero.to(torch.int32).cumsum(-1) <= need))
        else:  # "topk": the reference's own (implementation-defined) choice
            sel = torch.zeros_like(scores, dtype=torch.bool).scatter(-1, top_i, top_v > float("-inf"))
        tok = sel.repeat_interleave(g, dim=-1)[..., :t]                      # [B, T, T]
        kpos = torch.arange(t, device=x.device)[None, None, :]
        tail = (kpos >= complete * g) & (kpos <= qpos[None, :, None])
        return (tok | tail)[:, None]


def qsa_group_keys(ix: "QSAIndexer", ik_all, rpos=None, cs=None):
    """Raw indexer keys of the whole history [B, L, d] -> compressed group keys [B, G, d]: mean over each group of
    `indexer_compress_ratio` tokens (an incomplete last group is zero-padded, as in QSAIndexer; it is never
    selectable), RMSNorm, RoPE at the group's first token. rpos: the rotary positions of the history, [3, B, L]
    (needed when images or video moved them off the token index), or None for text (position = index); or cs, the
    (cos, sin) [B, L, r] of the history, as the one-shot forward has them."""
    c = ix.c
    b, L, d = ik_all.shape
    g = c.indexer_compress_ratio
    n_groups = (L + g - 1) // g
    kg = F.pad(ik_all, (0, 0, 0, n_groups * g - L)).reshape(b, n_groups, g, d)
    k = ix.k_layernorm(kg.float().mean(2).to(ik_all.dtype))
    first = (torch.arange(n_groups, device=ik_all.device) * g).clamp_max(L - 1)
    if cs is not None:
        cos, sin = cs[0].index_select(1, first), cs[1].index_select(1, first)
    else:
        cos, sin = rope_cos_sin(c, first[None] if rpos is None else rpos.index_select(-1, first), ik_all.dtype)
    return apply_rope(k, cos, sin)


def qsa_select(ix: "QSAIndexer", scores, qpos):
    """scores [B, Q, G] (ReLU'd head sums) of queries at positions qpos [Q] (or [B, Q]: each row its own positions,
    batched decoding) -> (selected groups bool [B, Q, G], complete groups per query [1 or B, Q, 1]). Only complete
    groups are candidates; tie rule `ix.zero_ties`."""
    c = ix.c
    g = c.indexer_compress_ratio
    n_groups = scores.shape[-1]
    complete = ((qpos.reshape(-1, qpos.shape[-1]) + 1) // g)[..., None]
    valid_g = torch.arange(n_groups, device=scores.device)[None, None, :] < complete
    scores = scores.masked_fill(~valid_g, float("-inf"))
    kbud = min(c.indexer_budget // g, n_groups)
    top_v, top_i = torch.topk(scores, kbud, dim=-1)
    if ix.zero_ties == "index":
        sel = torch.zeros_like(scores, dtype=torch.bool).scatter(-1, top_i, top_v > 0)
        zero = valid_g & (scores == 0)
        need = (kbud - sel.sum(-1, keepdim=True)).clamp_min(0)
        sel = sel | (zero & (zero.to(torch.int32).cumsum(-1) <= need))
    else:
        sel = torch.zeros_like(scores, dtype=torch.bool).scatter(-1, top_i, top_v > float("-inf"))
    return sel, complete


def qsa_attend(ix: "QSAIndexer", iq, kgroups, qpos, q, k_all, v_all, scale: float, block: int = 64):
    """QSA attention with index lists instead of a [T, L] mask (memory linear in the length; 2026-12-15).

    Per block of `block` queries: score the complete groups, select up to budget/g of them (same rule as the mask
    path), expand them to token indices plus the query's own incomplete group (up to g-1 tokens), gather those keys
    and values and attend over at most budget + g - 1 tokens. Equal to the masked dense path up to summation order.
    iq [B, T, h, d] (normed, RoPE'd); kgroups [B, G, d] from qsa_group_keys; qpos [T] (or [B, T], a position per
    row: batched decoding); q [B, H, T, D] (RoPE'd);
    k_all, v_all [B, kvH, L, D]. Returns o [B, T, H*D] (before the output gate)."""
    c = ix.c
    b, nh, t, dh = q.shape
    kvh, L = k_all.shape[1], k_all.shape[2]
    rep = nh // kvh
    g = c.indexer_compress_ratio
    n_groups = kgroups.shape[1]
    kbud = min(c.indexer_budget // g, n_groups)
    cand = torch.arange(n_groups, device=q.device)
    offs = torch.arange(g, device=q.device)
    outs = []
    qpos = qpos.reshape(-1, t)
    for s0 in range(0, t, block):
        qp = qpos[:, s0:s0 + block]
        n = qp.shape[1]
        sc = torch.einsum("bqhd,bkd->bqhk", iq[:, s0:s0 + n].float(), kgroups.float()).relu().sum(-2)
        sc = sc / math.sqrt(iq.shape[-1])
        sel, complete = qsa_select(ix, sc, qp)
        # the selected groups first, in index order: a static-shape way to list them
        order = sel.to(torch.int64) * (n_groups + 1) + (n_groups - cand)
        gidx = torch.topk(order, kbud, dim=-1).indices                                  # [B, n, kbud]
        gok = sel.gather(-1, gidx)
        tok = (gidx[..., None] * g + offs).flatten(-2)                                 # [B, n, kbud*g]
        tok_ok = gok[..., None].expand(*gok.shape, g).flatten(-2)
        tail = (complete * g + offs[:-1]).expand(b, n, g - 1)                          # own incomplete group
        tail_ok = tail <= qp[:, :, None]
        idx = torch.cat([tok, tail], dim=-1).clamp(0, L - 1)                           # [B, n, S]
        ok = torch.cat([tok_ok, tail_ok], dim=-1)
        sn = idx.shape[-1]
        flat = idx.reshape(b, 1, n * sn, 1).expand(b, kvh, n * sn, dh)
        kg = k_all.gather(2, flat).reshape(b, kvh, n, sn, dh)
        vg = v_all.gather(2, flat).reshape(b, kvh, n, sn, dh)
        qb = q[:, :, s0:s0 + n].reshape(b, kvh, rep, n, dh)
        s = torch.einsum("bgrnd,bgnsd->bgrns", qb, kg) * scale
        s = s + torch.where(ok, 0.0, torch.finfo(s.dtype).min).to(s.dtype)[:, None, None]
        p = torch.softmax(s, dim=-1, dtype=torch.float32).to(q.dtype)
        outs.append(torch.einsum("bgrns,bgnsd->bgrnd", p, vg).reshape(b, nh, n, dh))
    return torch.cat(outs, dim=2).transpose(1, 2).reshape(b, t, nh * dh)


class Attention(nn.Module):
    def __init__(self, c: Qwen4TextConfig):
        super().__init__()
        self.c = c
        self.q_proj = nn.Linear(c.hidden_size, c.num_attention_heads * c.head_dim * 2, bias=False)
        self.k_proj = nn.Linear(c.hidden_size, c.num_key_value_heads * c.head_dim, bias=False)
        self.v_proj = nn.Linear(c.hidden_size, c.num_key_value_heads * c.head_dim, bias=False)
        self.o_proj = nn.Linear(c.num_attention_heads * c.head_dim, c.hidden_size, bias=False)
        self.q_norm = RMSNorm(c.head_dim, eps=c.rms_norm_eps)
        self.k_norm = RMSNorm(c.head_dim, eps=c.rms_norm_eps)
        self.indexer = QSAIndexer(c)

    def forward(self, x, cos, sin, mask, indexed: bool):
        c = self.c
        b, t, _ = x.shape
        q, gate = self.q_proj(x).view(b, t, -1, 2 * c.head_dim).chunk(2, dim=-1)
        gate = gate.reshape(b, t, -1)
        q = self.q_norm(q).transpose(1, 2)
        k = self.k_norm(self.k_proj(x).view(b, t, -1, c.head_dim)).transpose(1, 2)
        v = self.v_proj(x).view(b, t, -1, c.head_dim).transpose(1, 2)
        q, k = apply_rope(q, cos[:, None], sin[:, None]), apply_rope(k, cos[:, None], sin[:, None])
        if indexed and self.indexer.impl == "gather":
            ix = self.indexer
            d = c.indexer_head_dim
            iq, ik = torch.split(ix.index_qk_proj(x), [c.indexer_n_heads * d, c.indexer_kv_heads * d], dim=-1)
            iq = apply_rope(ix.q_layernorm(iq.reshape(b, t, -1, d)), cos[:, :, None], sin[:, :, None])
            kgroups = qsa_group_keys(ix, ik.reshape(b, t, d), cs=(cos, sin))
            o = qsa_attend(ix, iq, kgroups, torch.arange(t, device=x.device), q, k, v, c.head_dim ** -0.5)
            return self.o_proj(o * torch.sigmoid(gate))
        if indexed:
            mask = self.indexer(x, cos, sin)
        rep = c.num_attention_heads // c.num_key_value_heads
        k, v = repeat_heads(k, rep, 1), repeat_heads(v, rep, 1)
        s = torch.matmul(q, k.transpose(2, 3)) * c.head_dim ** -0.5
        s = s + torch.where(mask, 0.0, torch.finfo(s.dtype).min).to(s.dtype)
        p = torch.softmax(s, dim=-1, dtype=torch.float32).to(q.dtype)
        o = torch.matmul(p, v).transpose(1, 2).reshape(b, t, -1)
        return self.o_proj(o * torch.sigmoid(gate))


# ------------------------------------------------------------------------------------------------------------ model
class DecoderLayer(nn.Module):
    def __init__(self, c: Qwen4TextConfig, idx: int):
        super().__init__()
        self.layer_type = c.layer_types[idx]
        if self.layer_type == "linear_attention":
            self.linear_attn = GatedDeltaNet(c)
        else:
            self.self_attn = Attention(c)
        self.mlp = SparseMoeBlock(c)
        self.ple = PLELayer(c, c.ple_layer_ids.index(idx + 1)) if idx + 1 in c.ple_layer_ids else None
        self.attn_hyper_connection = GatedResidual(c)
        self.mlp_hyper_connection = GatedResidual(c)

    def forward(self, x, cos, sin, mask, valid, ngram, indexed):
        if self.ple is not None:
            x = x + self.ple(x, ngram, valid)
        h, res, inj = self.attn_hyper_connection(x)
        if self.layer_type == "linear_attention":
            h = self.linear_attn(h, valid)
        else:
            h = self.self_attn(h, cos, sin, mask, indexed)
        x = res + (h.unsqueeze(-2) * inj.unsqueeze(-1)).flatten(-2)
        h, res, inj = self.mlp_hyper_connection(x)
        h = self.mlp(h, valid)
        return res + (h.unsqueeze(-2) * inj.unsqueeze(-1)).flatten(-2)


class Qwen4TextModel(nn.Module):
    """Parameters live under the same names as `model.language_model.*` of the checkpoint."""

    def __init__(self, c: Qwen4TextConfig):
        super().__init__()
        self.c = c
        self.embed_tokens = nn.Embedding(c.vocab_size, c.hidden_size)
        self.layers = nn.ModuleList([DecoderLayer(c, i) for i in range(c.num_hidden_layers)])
        self.hyper_connection_mixer = GatedResidual(c, use_combine=False)

    def set_moe_capacity(self, capacity: Optional[int]):
        for layer in self.layers:
            layer.mlp.capacity = capacity

    def dropped_tokens(self) -> int:
        return int(sum(int(l.mlp.last_dropped) for l in self.layers if l.mlp.last_dropped is not None))

    def forward(self, input_ids, valid, ngram, attention: str = "causal", block_ids=None, return_layers=(),
                position_ids=None, visual=None):
        """input_ids, valid [B, T] (right padding, valid 1/0); ngram [B, T, n_heads] int32 from `ngram_ids`.
        attention: causal | noncausal | indexed. position_ids: [3, B, T] M-RoPE positions (images / video; see
        qwen4_vision.rope_positions), default the token index. visual: (mask [B, T] bool, features [N, H]) — the
        vision encoder's outputs replace the embeddings of the image / video pad tokens, in order. Returns the mixer
        output [B, T, H] (the readout hidden state: Qwen4 has no separate final norm) and the hyper-stream states of
        `return_layers`."""
        c = self.c
        b, t = input_ids.shape
        if attention != "indexed" and t > c.indexer_budget:
            raise ValueError(f"dense {attention} attention equals QSA only up to {c.indexer_budget} tokens, got {t}")
        valid = valid.to(self.embed_tokens.weight.dtype)
        x = self.embed_tokens(input_ids.long())
        if visual is not None:
            vm, feats = visual
            x = x.masked_scatter(vm[..., None].expand_as(x), feats.to(x.dtype))
        pos = torch.arange(t, device=x.device)[None] if position_ids is None else position_ids
        cos, sin = rope_cos_sin(c, pos, x.dtype)
        mask = None if attention == "indexed" else full_attention_mask(valid, attention, block_ids)
        x = x.repeat(1, 1, c.hc_count)
        kept = {}
        for i, layer in enumerate(self.layers):
            x = layer(x, cos, sin, mask, valid, ngram, attention == "indexed")
            if i in return_layers:
                kept[i] = x
        return self.hyper_connection_mixer(x), kept


# ----------------------------------------------------------------------------------------------------------- loading
NGRAM_SHARD = ".ple.ple_embedding.ngram_embedding.shard_"


def remap_checkpoint_keys(state: dict, prefix: str = "model.language_model.") -> dict:
    """Checkpoint keys -> Qwen4TextModel keys. The n-gram table is stored in numbered row shards (`shard_0` ..),
    concatenated here in numeric order; reference-only buffers (multipliers, sizes, offsets) are dropped because the
    host computes them."""
    out, shards = {}, {}
    for key, value in state.items():
        if not key.startswith(prefix):
            continue
        k = key[len(prefix):]
        if NGRAM_SHARD in k:
            layer, n = k.split(NGRAM_SHARD)
            shards.setdefault(layer, {})[int(n.split(".")[0])] = value
            continue
        if ".ple_embedding." in k:
            if k.endswith("ngram_embedding.weight"):
                out[k.replace(".ple_embedding.ngram_embedding.", ".ngram_embedding.")] = value
            continue
        out[k] = value
    for layer, parts in shards.items():
        out[f"{layer}.ple.ngram_embedding.weight"] = torch.cat([parts[i] for i in sorted(parts)], dim=0)
    return out


# --------------------------------------------------------------------------------------------------------------- MTP
class MTP(nn.Module):
    """Qwen4's multi-token-prediction head (checkpoint prefix `mtp.`; `transformers` does not load it, so there is no
    reference implementation to test against: the layout follows the checkpoint's tensor shapes and the open-source
    serving implementations of Qwen4 MTP, and it is checked on the real weights by how often its guess is right).

    At position t it reads the trunk's hyper-connection streams after the last layer (h_t, width hc*H, before the
    final mixer) and the embedding of token t+1, and guesses token t+2:
        e = fc_embedding(norm_e(embed(x_{t+1})))                    [B, T, H]
        s = fc_hidden(norm_h(h_t).view(hc, H)) + e (every stream)   [B, T, hc*H]
        y = mixer(layer(s))                                         one full-attention + MoE layer (no PLE)
    logits = lm_head(y), with the trunk's lm_head. Its attention has its own key / value cache over the positions it
    has seen, at the trunk's rotary positions of slot t.
    """

    def __init__(self, c: Qwen4TextConfig):
        super().__init__()
        self.c = c
        self.mc = Qwen4TextConfig(**{**c.__dict__, "num_hidden_layers": 1, "layer_types": ["full_attention"],
                                     "ple_layer_ids": []})
        self.pre_fc_norm_embedding = RMSNorm(c.hidden_size, eps=c.rms_norm_eps)
        self.pre_fc_norm_hidden = RMSNorm(c.hc_count * c.hidden_size, eps=c.rms_norm_eps)
        self.fc_embedding = nn.Linear(c.hidden_size, c.hidden_size, bias=False)
        self.fc_hidden = nn.Linear(c.hidden_size, c.hidden_size, bias=False)
        self.layers = nn.ModuleList([DecoderLayer(self.mc, 0)])
        self.hyper_connection_mixer = GatedResidual(self.mc, use_combine=False)

    def fuse(self, streams, next_embeds):
        """streams [B, T, hc*H], next_embeds [B, T, H] -> the layer input [B, T, hc*H]."""
        c = self.c
        b, t, _ = streams.shape
        e = self.fc_embedding(self.pre_fc_norm_embedding(next_embeds).to(next_embeds.dtype))
        h = self.fc_hidden(self.pre_fc_norm_hidden(streams).to(streams.dtype).view(b, t, c.hc_count, c.hidden_size))
        return (e.unsqueeze(-2) + h).view(b, t, -1)

    def forward(self, streams, next_embeds, valid, attention: str = "causal", position_ids=None):
        """One shot over a whole sequence: streams [B, T, hc*H] (trunk, last layer, before the mixer); next_embeds
        [B, T, H] = embed_tokens(x_{t+1}); position_ids as Qwen4TextModel. Returns the hidden state [B, T, H]."""
        b, t, _ = streams.shape
        valid = valid.to(streams.dtype)
        x = self.fuse(streams, next_embeds)
        pos = torch.arange(t, device=x.device)[None] if position_ids is None else position_ids
        cos, sin = rope_cos_sin(self.mc, pos, x.dtype)
        mask = None if attention == "indexed" else full_attention_mask(valid, attention, None)
        x = self.layers[0](x, cos, sin, mask, valid, None, attention == "indexed")
        return self.hyper_connection_mixer(x)


def remap_mtp_keys(state: dict, prefix: str = "mtp.") -> dict:
    return {k[len(prefix):]: v for k, v in state.items() if k.startswith(prefix)}
