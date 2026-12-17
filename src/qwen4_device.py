"""The whole Qwen4 port on NeuronCores: layers split over cores, static-shape state, chunked prefill + decode.

Every decoder layer stays resident on a NeuronCore, one process per core
(`NEURON_RT_VISIBLE_CORES`), and a request flows through the cores in layer order. The host keeps what is a lookup
or is cheap: token embeddings and the n-gram (PLE) table rows (41 GB, memory-mapped). The final mixer and lm_head
run on the last core by default (on the host in fp32 with --no-device-head).

Every call to a layer is one *chunk*: T new tokens (T in {1, 512, 1024, 2048}, right-padded) at positions p0 .. p0+T-1,
with the layer's state as fixed-size tensors that go in and come out (functional, so one compiled graph per
(layer kind, T, Lmax) serves every p0; p0 is a tensor):
  * GatedDeltaNet: conv inputs [1, C, K-1] and the recurrent state [1, Hv, Dk, Dv] (fp32). Padding tokens get g = 0 and
    beta = 0, so they neither decay nor update the state: the carried state is exact (the one-shot forward of
    qwen4_neuron does not need this; its padding positions still decay the state);
  * attention: key / value caches [1, kvH, Lmax, D], raw indexer keys [1, Lmax, d] and the M-RoPE positions of the
    cached tokens [3, 1, Lmax] (fp32; QSA ropes each compressed key group at its first token), written at
    p0 .. p0+T-1 by a gather + where (no scatter); QSA over the cache by index lists (qn.qsa_attend), causal by
    position, so cache rows past the current token are never read;
  * PLE: its gated conv input, last (K-1) * dilation positions.
A prompt longer than 2048 tokens is fed in 2048-token chunks (chunked prefill); a decode step is a chunk with T = 1.
Speculative decoding with the MTP head (Engine.generate(..., mtp=True)): the MTP layer lives on the last core next to
the lm_head and guesses the token after next; the trunk checks the guess in a chunk of T = 2 (the token it already
knows and the guess). A chunk of T = 2 also returns the GatedDeltaNet / conv states after its first token: when the
guess is wrong the stage swaps them in (rollback) and the second token is forgotten (attention cache rows past the
current position are never read, and are overwritten by the next token).
Decode MoE: the router's 8 experts are gathered per token (Experts.gather_below) instead of the [E, capacity, H]
dispatch buffer.

`Stage` runs a list of layers on one device (in process: CPU tests, or one NeuronCore); `Engine` drives the stages,
either in process or one worker process per core (`spawn=True`).
"""
from __future__ import annotations

import math
import os
import time as _t
from typing import Optional

import torch
import torch.nn.functional as F

import qwen4_neuron as qn
import qwen4_generate as qg

CHUNKS = (512, 1024, 2048)  # prefill chunk buckets; decode is T = 1


def _tail(full: torch.Tensor, start: torch.Tensor, n: int) -> torch.Tensor:
    """full [B, C, P]: the n columns starting at tensor index `start` ([] or [B]: per row) (gather, static shape)."""
    idx = (start.reshape(-1, 1) + torch.arange(n, device=full.device)).view(-1, 1, n)
    return full.gather(-1, idx.expand(full.shape[0], full.shape[1], n))


def _conv_state(x, weight, prev, dilation, nvalid, mid: bool = False):
    """Causal depthwise conv of x [B, C, T] continuing `prev` [B, C, n]; returns (pre-activation [B, C, T], the
    conv input of the last n valid positions[, the same after the first position (mid=True)])."""
    n = prev.shape[-1]
    full = torch.cat([prev.to(x.dtype), x], dim=-1)
    t, k = x.shape[-1], weight.shape[-1]
    fw, wf = full.float(), weight.float()  # the taps in fp32 (bf16 on the device)
    out = sum(fw[..., j * dilation: j * dilation + t] * wf[:, j:j + 1] for j in range(k))
    if mid:
        return out.to(x.dtype), _tail(full, nvalid, n), _tail(full, torch.ones_like(nvalid), n)
    return out.to(x.dtype), _tail(full, nvalid, n)


def _cache_write(cache, new, p0, dim: int, bdim: int = 0):
    """cache with positions p0 .. p0+T-1 along `dim` replaced by `new` (T along dim). p0: [] or [B], one start per
    row of the batch dimension `bdim` (batched decoding)."""
    L, t = cache.shape[dim], new.shape[dim]
    shape = [1] * cache.dim()
    shape[dim] = L
    pshape = [1] * cache.dim()
    pshape[bdim] = -1
    rel = torch.arange(L, device=cache.device).view(shape) - p0.reshape(pshape)
    inwin = (rel >= 0) & (rel < t)
    idx = rel.clamp(0, t - 1).expand(*[cache.shape[i] if i != dim else L for i in range(cache.dim())])
    return torch.where(inwin, new.gather(dim, idx), cache)


def gdn_chunk(m: qn.GatedDeltaNet, x, valid, nvalid, conv, rec):
    """T = 2 (the speculative check) also returns the conv and recurrent states after the first token."""
    c = m.c
    b, t, _ = x.shape
    x = (x * valid[:, :, None]).to(x.dtype)
    out = _conv_state(m.in_proj_qkv(x).transpose(1, 2), m.conv1d.weight.squeeze(1), conv, 1, nvalid, mid=t == 2)
    qkv, conv = out[0], out[1]
    qkv = qn.ACT[c.hidden_act](qkv).to(x.dtype).transpose(1, 2)
    q, k, v = torch.split(qkv, [m.key_dim, m.key_dim, m.value_dim], dim=-1)
    q = q.reshape(b, t, -1, c.linear_key_head_dim)
    k = k.reshape(b, t, -1, c.linear_key_head_dim)
    v = v.reshape(b, t, -1, c.linear_value_head_dim)
    z = m.in_proj_z(x).reshape(b, t, -1, c.linear_value_head_dim)
    vm = valid[:, :, None].float()
    beta = m.in_proj_b(x).sigmoid() * vm.to(x.dtype)
    g = -m.A_log.float().exp() * F.softplus(m.in_proj_a(x).float() + m.dt_bias) * vm
    mids = []
    if t == 1:
        o, rec = qg.recurrent_gated_delta_step(q, k, v, g, beta, rec)
    elif t == 2:  # two recurrent steps: the state after the first token is kept for a rollback
        o0, rec_mid = qg.recurrent_gated_delta_step(q[:, :1], k[:, :1], v[:, :1], g[:, :1], beta[:, :1], rec)
        o1, rec = qg.recurrent_gated_delta_step(q[:, 1:], k[:, 1:], v[:, 1:], g[:, 1:], beta[:, 1:], rec_mid)
        o = torch.cat([o0, o1], 1)
        mids = [out[2], rec_mid]
    else:
        o, rec = qn.chunk_gated_delta_rule(q, k, v, g, beta, initial_state=rec, return_state=True)
    o = m.norm(o.reshape(-1, c.linear_value_head_dim), z.reshape(-1, c.linear_value_head_dim))
    return m.out_proj(o.reshape(b, t, -1)), conv, rec, mids


def attn_chunk(m: qn.Attention, x, p0, rpos, kc, vc, ikc, rpc, dense: bool = False):
    """rpos [3, B, T]: M-RoPE positions of the new tokens (equal axes for text); rpc [3, B, Lmax] those of the cache.
    p0: [] (one sequence) or [B] (batched decoding: each row its own position)."""
    c = m.c
    b, t, _ = x.shape
    qpos = p0.reshape(-1, 1) + torch.arange(t, device=x.device)                  # [1 or B, T]
    rpc = _cache_write(rpc, rpos.to(rpc.dtype), p0, 2, bdim=1)
    cos, sin = qn.rope_cos_sin(c, rpos, x.dtype)
    q, gate = m.q_proj(x).view(b, t, -1, 2 * c.head_dim).chunk(2, dim=-1)
    gate = gate.reshape(b, t, -1)
    q = m.q_norm(q).transpose(1, 2)
    k = m.k_norm(m.k_proj(x).view(b, t, -1, c.head_dim)).transpose(1, 2)
    v = m.v_proj(x).view(b, t, -1, c.head_dim).transpose(1, 2)
    q, k = qn.apply_rope(q, cos[:, None], sin[:, None]), qn.apply_rope(k, cos[:, None], sin[:, None])
    kc, vc = _cache_write(kc, k.to(kc.dtype), p0, 2), _cache_write(vc, v.to(vc.dtype), p0, 2)
    ix = m.indexer
    d = c.indexer_head_dim
    iq, ik = torch.split(ix.index_qk_proj(x), [c.indexer_n_heads * d, c.indexer_kv_heads * d], dim=-1)
    iq = qn.apply_rope(ix.q_layernorm(iq.reshape(b, t, -1, d)), cos[:, :, None], sin[:, :, None])
    ikc = _cache_write(ikc, ik.reshape(b, t, d).to(ikc.dtype), p0, 1)
    if dense:
        # every valid token is within the QSA budget: QSA selects every complete group plus the own tail, i.e. plain
        # causal attention (exact). Dense over the first `budget` cache rows instead of per-query gathers.
        dl = min(c.indexer_budget, kc.shape[2])
        rep = c.num_attention_heads // c.num_key_value_heads
        kk, vv = qn.repeat_heads(kc[:, :, :dl], rep, 1), qn.repeat_heads(vc[:, :, :dl], rep, 1)
        s = torch.matmul(q, kk.transpose(2, 3).to(q.dtype)) * c.head_dim ** -0.5
        allow = (torch.arange(dl, device=x.device)[None, None, :] <= qpos[:, :, None])[:, None]
        s = s + torch.where(allow, 0.0, torch.finfo(s.dtype).min).to(s.dtype)
        p = torch.softmax(s, dim=-1, dtype=torch.float32).to(q.dtype)
        o = torch.matmul(p, vv.to(q.dtype)).transpose(1, 2).reshape(b, t, -1)
    else:
        o = qn.qsa_attend(ix, iq, qn.qsa_group_keys(ix, ikc, rpc), qpos, q, kc, vc, c.head_dim ** -0.5)
    return m.o_proj(o * torch.sigmoid(gate)), kc, vc, ikc, rpc


def ple_chunk(m: qn.PLELayer, x, emb, valid, nvalid, conv):
    c = m.c
    key = m.norm_key(m.key_proj(emb)).unflatten(-1, (c.hc_count, c.hidden_size))
    value = m.value_proj(emb)
    query = m.norm_query(x).unflatten(-1, (c.hc_count, c.hidden_size))
    gate = (key * query).sum(-1, keepdim=True) / math.sqrt(c.hidden_size)
    gate = gate.abs().clamp_min(1e-6).sqrt() * gate.sign()
    gv = torch.sigmoid(gate) * value.unsqueeze(-2)
    gv_normed = m.norm_conv(gv.flatten(-2))
    gv = gv.flatten(-2)
    mk = valid[:, :, None]
    gv, gv_normed = (gv * mk).to(gv.dtype), (gv_normed * mk).to(gv_normed.dtype)
    res = _conv_state(gv_normed.transpose(1, 2), m.conv1d.weight.squeeze(1), conv, c.ngram_size, nvalid,
                      mid=x.shape[1] == 2)
    out = res[0]
    return (gv + F.silu(out).to(gv_normed.dtype).transpose(1, 2)).to(x.dtype), res[1], list(res[2:])


class ChunkLayer(torch.nn.Module):
    """One decoder layer as a pure function of (x, p0, rpos, valid, emb, *state) -> (y, *state); with T = 2 also
    (*states after the first token): GatedDeltaNet conv and recurrent, then PLE conv, those the layer has."""

    def __init__(self, layer: qn.DecoderLayer):
        super().__init__()
        self.layer = layer

    def forward(self, x, p0, rpos, valid, emb, dense: bool, *st):
        L = self.layer
        nvalid = valid.float().sum(-1).to(torch.int64)  # [B]; in fp32: bf16 holds integers exactly only to 256
        st = list(st)
        ple_mid, gdn_mid = [], []
        if L.ple is not None:
            y, st[-1], ple_mid = ple_chunk(L.ple, x, emb, valid, nvalid, st[-1])
            x = x + y
        h, res, inj = L.attn_hyper_connection(x)
        if L.layer_type == "linear_attention":
            h, st[0], st[1], gdn_mid = gdn_chunk(L.linear_attn, h, valid, nvalid, st[0], st[1])
        else:
            h, st[0], st[1], st[2], st[3] = attn_chunk(L.self_attn, h, p0, rpos, st[0], st[1], st[2], st[3], dense)
        x = res + (h.unsqueeze(-2) * inj.unsqueeze(-1)).flatten(-2)
        h, res, inj = L.mlp_hyper_connection(x)
        h = L.mlp(h, valid)
        return (res + (h.unsqueeze(-2) * inj.unsqueeze(-1)).flatten(-2), *st, *gdn_mid, *ple_mid)


def new_state(layer: qn.DecoderLayer, lmax: int, dtype, device, batch: int = 1):
    """Zero state of one layer for `batch` sequences (batch dimension 0; dim 1 for the rotary positions)."""
    c = layer.ple.c if layer.ple is not None else (layer.linear_attn.c if layer.layer_type == "linear_attention"
                                                    else layer.self_attn.c)
    if layer.layer_type == "linear_attention":
        m = layer.linear_attn
        conv_dim = 2 * m.key_dim + m.value_dim
        st = [torch.zeros(batch, conv_dim, c.linear_conv_kernel_dim - 1, dtype=dtype, device=device),
              torch.zeros(batch, c.linear_num_value_heads, c.linear_key_head_dim, c.linear_value_head_dim,
                          dtype=torch.float32, device=device)]
    else:
        st = [torch.zeros(batch, c.num_key_value_heads, lmax, c.head_dim, dtype=dtype, device=device),
              torch.zeros(batch, c.num_key_value_heads, lmax, c.head_dim, dtype=dtype, device=device),
              torch.zeros(batch, lmax, c.indexer_head_dim, dtype=dtype, device=device),
              torch.zeros(3, batch, lmax, dtype=torch.float32, device=device)]
    if layer.ple is not None:
        hc = c.hidden_size * c.hc_count
        st.append(torch.zeros(batch, hc, (c.ple_conv_kernel_size - 1) * c.ngram_size, dtype=dtype, device=device))
    return st


def state_bdims(layer: qn.DecoderLayer):
    """The batch dimension of each state tensor of new_state."""
    if layer.layer_type == "linear_attention":
        d = [0, 0]
    else:
        d = [0, 0, 0, 1]
    return d + ([0] if layer.ple is not None else [])


class Insert(torch.nn.Module):
    """Copy one sequence's state (batch 1) into row `slot` of a batched state: where(onehot, small, big)."""

    def __init__(self, bdims):
        super().__init__()
        self.bdims = tuple(bdims)

    def forward(self, onehot, *pairs):
        out = []
        for k, bd in enumerate(self.bdims):
            big, small = pairs[2 * k], pairs[2 * k + 1]
            shape = [1] * big.dim()
            shape[bd] = -1
            out.append(torch.where(onehot.view(shape) > 0, small.to(big.dtype), big))
        return tuple(out)


class BatchHead(torch.nn.Module):
    """Greedy next token of every row of a batched decode step: x [B, 1, hc*H] -> token ids [B] (int64)."""

    def __init__(self, head: "Head"):
        super().__init__()
        self.head = head

    def forward(self, x):
        h = self.head.mixer(x)
        return F.linear(h, self.head.weight).float()[:, 0].argmax(-1)


class Head(torch.nn.Module):
    """Final mixer + lm_head on the device of the last stage: logits of one position (decode). On the host in fp32
    the [248k, 2048] lm_head took ~75-80 ms per token (memory-bound, 2 GB per step; 2026-12-16 bench)."""

    def __init__(self, mixer, lm_head_weight):
        super().__init__()
        self.mixer = mixer
        self.weight = torch.nn.Parameter(lm_head_weight, requires_grad=False)

    def forward(self, x, idx):
        h = self.mixer(x.index_select(1, idx))
        return F.linear(h, self.weight).float()[0, 0]


class MTPChunk(torch.nn.Module):
    """The MTP head over the slots of the trunk's last chunk, on the last stage's device: (streams of the trunk's
    last layer [1, T, hc*H], embeddings of the next tokens [1, T, H], p0, rpos, valid, idx, dense, *its attention
    state) -> (logits of slot idx [V] fp32, *state). Shares the lm_head with Head."""

    def __init__(self, mtp: qn.MTP, head: "Head"):
        super().__init__()
        self.mtp, self.head = mtp, head
        self.layer = ChunkLayer(mtp.layers[0])

    def forward(self, streams, next_emb, p0, rpos, valid, idx, dense: bool, *st):
        x = self.mtp.fuse(streams, next_emb)
        out = self.layer(x, p0, rpos, valid, None, dense, *st)
        h = self.mtp.hyper_connection_mixer(out[0].index_select(1, idx))
        return (F.linear(h, self.head.weight).float()[0, 0], *out[1:5])


class Stage:
    """Layers resident on one device; their states for the current sequence."""

    def __init__(self, layers: dict, device: str, dtype, compile_: bool, head: "Head | None" = None,
                 mtp: "qn.MTP | None" = None):
        self.layers, self.device, self.dtype = layers, device, dtype
        self.head = self.mtp = None
        if head is not None:
            head = head.to(device, dtype)
            self.head = torch.compile(head, backend="neuron", dynamic=False) if compile_ else head
        self.last_x = self.last_args = None
        self.fns = {}
        for i, layer in layers.items():
            self._moe_setup(layer)
            fn = ChunkLayer(layer).to(device)
            self.fns[i] = torch.compile(fn, backend="neuron", dynamic=False, fullgraph=False) if compile_ else fn
        if mtp is not None:  # needs the head (shared lm_head)
            self._moe_setup(mtp.layers[0])
            fn = MTPChunk(mtp.to(device, dtype), head).to(device)
            self.mtp = torch.compile(fn, backend="neuron", dynamic=False, fullgraph=False) if compile_ else fn
            self.mtp_layer = mtp.layers[0]
        self.state, self.mid = {}, {}
        # batched decoding: one state per slot, prefilled one sequence at a time and copied in (insert)
        self.bstate, self.last_bx = {}, None
        self.ins = {}
        for i, layer in layers.items():
            fn = Insert(state_bdims(layer))
            self.ins[i] = torch.compile(fn, backend="neuron", dynamic=False) if compile_ else fn
        self.bhead = None
        if self.head is not None:
            fn = BatchHead(head)
            self.bhead = torch.compile(fn, backend="neuron", dynamic=False) if compile_ else fn

    def _moe_setup(self, layer):
        layer.mlp.experts.gather_below = 64
        layer.mlp.experts.dispatch = os.environ.get("QWEN4_MOE_DISPATCH", "blocks")
        layer.mlp.capacity = "host" if self.device != "cpu" else "auto"

    def reset(self, lmax: int):
        self.state = {i: new_state(l, lmax, self.dtype, self.device) for i, l in self.layers.items()}
        if self.mtp is not None:
            self.mtp_state = new_state(self.mtp_layer, lmax, self.dtype, self.device)
        self.mid = {}

    def reset_batch(self, slots: int, lmax: int):
        self.bstate = {i: new_state(l, lmax, self.dtype, self.device, slots) for i, l in self.layers.items()}
        self.slots = slots

    def insert(self, slot: int):
        """Copy the state of the last prefilled sequence into batch row `slot`."""
        onehot = (torch.arange(self.slots) == slot).to(torch.float32).to(self.device)
        for i in self.layers:
            pairs = [t for pair in zip(self.bstate[i], self.state[i]) for t in pair]
            self.bstate[i] = list(self.ins[i](onehot, *pairs))

    @torch.no_grad()
    def run_batch(self, x, p0, rpos, valid, emb, dense: bool = False):
        """One decode step of every slot: x [B, 1, hc*H], p0 [B] int64, rpos [3, B, 1], valid [B, 1] (0: free slot,
        its state is left as it was), emb [B, 1, ...] (PLE rows)."""
        dv = self.device
        x, valid = x.to(dv, self.dtype), valid.to(dv, self.dtype)
        p0, rpos = p0.to(dv), rpos.to(dv, torch.float32)
        for i in sorted(self.layers):
            e = emb.to(dv, self.dtype) if (emb is not None and self.layers[i].ple is not None) else None
            out = self.fns[i](x, p0, rpos, valid, e, dense, *self.bstate[i])
            x, self.bstate[i] = out[0], list(out[1:1 + len(self.bstate[i])])
        self.last_bx = x
        return x.to("cpu")

    @torch.no_grad()
    def batch_next(self):
        return self.bhead(self.last_bx).to("cpu")

    def rollback(self):
        """Forget the second token of the last T = 2 chunk: GatedDeltaNet and conv states back to after the first."""
        for i, mid in self.mid.items():
            L, st = self.layers[i], self.state[i]
            k = 0
            if L.layer_type == "linear_attention":
                st[0], st[1] = mid[0], mid[1]
                k = 2
            if L.ple is not None:
                st[-1] = mid[k]
        self.mid = {}

    @torch.no_grad()
    def mtp_logits(self, next_emb, nvalid: int, idx: int):
        """The MTP head over the slots of the last trunk chunk (the first nvalid of them; its state advances over
        them): logits of slot idx, i.e. the guess for the token two after it."""
        p0t, rpos, valid, dense = self.last_args
        dv = self.device
        if nvalid != int(valid.float().sum()):
            valid = (torch.arange(valid.shape[1]) < nvalid).to(dv, self.dtype)[None]
        t = self.last_x.shape[1]
        e = torch.zeros(1, t, next_emb.shape[-1], dtype=self.dtype)
        e[:, :next_emb.shape[1]] = next_emb.to(self.dtype)
        out = self.mtp(self.last_x, e.to(dv), p0t, rpos, valid, torch.tensor([idx], dtype=torch.int64).to(dv), dense,
                       *self.mtp_state)
        self.mtp_state = list(out[1:])
        return out[0].to("cpu")

    @torch.no_grad()
    def run(self, x, p0: int, rpos, valid, emb, dense: bool = False):
        dv = self.device
        x, valid = x.to(dv, self.dtype), valid.to(dv, self.dtype)
        p0t = torch.tensor(p0, dtype=torch.int64).to(dv)
        rpos = rpos.to(dv, torch.float32)
        prof = os.environ.get("QWEN4_PROFILE") == "1"
        self.layer_ms = {}
        self.mid = {}
        self.last_args = (p0t, rpos, valid, dense)
        for i in sorted(self.layers):
            t0 = _t.perf_counter()
            e = emb.to(dv, self.dtype) if (emb is not None and self.layers[i].ple is not None) else None
            out = self.fns[i](x, p0t, rpos, valid, e, dense, *self.state[i])
            n = len(self.state[i])
            x, self.state[i] = out[0], list(out[1:1 + n])
            if len(out) > 1 + n:
                self.mid[i] = list(out[1 + n:])
            if prof:  # sync: wait for this layer's result
                float(x[0, 0, 0].to("cpu"))
                self.layer_ms[i] = round(1000 * (_t.perf_counter() - t0), 2)
        self.last_x = x
        return x.to("cpu")

    @torch.no_grad()
    def logits(self, pos: int):
        return self.head(self.last_x, torch.tensor([pos], dtype=torch.int64).to(self.device)).to("cpu")


# ------------------------------------------------------------------------------------------- worker processes (spawn)
def _worker(core: int, layer_ids: list, conn, model_dir: str, dtype_name: str, compile_: bool, with_head: bool,
            with_vision: bool = False, with_mtp: bool = False):
    os.environ["NEURON_RT_VISIBLE_CORES"] = str(core)
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).parent))
    import torch_neuronx  # noqa: F401
    import torch._dynamo.config as dyn
    for k in ("cache_size_limit", "recompile_limit", "accumulated_cache_size_limit", "accumulated_recompile_limit"):
        if hasattr(dyn, k):
            setattr(dyn, k, 4096)
    torch.set_num_threads(4)  # 12 workers on one host: no thread oversubscription
    import weights as wt
    dtype = torch.bfloat16 if dtype_name == "bf16" else torch.float32
    wt.DTYPE = dtype
    try:
        hf_cfg, our_cfg = _configs(Path(model_dir))
        w = wt.Weights(Path(model_dir))
        layers = {}
        for i in layer_ids:
            layer = wt.build_layer(our_cfg, i, w)
            if layer.ple is not None:
                layer.ple.ngram_embedding = torch.nn.Embedding(1, 1)  # rows come from the host
            layers[i] = layer.to(dtype).to("neuron")
        head = None
        if with_head:
            mixer = qn.GatedResidual(our_cfg, use_combine=False)
            mixer.load_state_dict(w.prefix("model.language_model.hyper_connection_mixer."))
            head = Head(mixer, w.get("lm_head.weight")).eval()
        mtp = wt.build_mtp(our_cfg, w).to(dtype).to("neuron") if with_mtp else None
        stage = Stage(layers, "neuron", dtype, compile_, head, mtp)
        venc = None
        if with_vision:  # the vision encoder (0.45B) shares this core with its layers; one graph per patch bucket
            import qwen4_vision as qv
            enc = qv.load_encoder(Path(model_dir), dtype).to("neuron")
            venc = torch.compile(enc, backend="neuron", dynamic=False) if compile_ else enc
        conn.send(("ready", core))
    except Exception as e:  # noqa: BLE001
        import traceback
        conn.send(("error", traceback.format_exc()))
        return
    while True:
        msg = conn.recv()
        try:
            if msg[0] == "reset":
                stage.reset(msg[1])
                conn.send(("ok",))
            elif msg[0] == "run":
                _, x, p0, rpos, valid, emb, dense = msg
                conn.send(("ok", stage.run(x, p0, rpos, valid, emb, dense)))
            elif msg[0] == "vision":
                px, idx, wts, cos, sin, valid = msg[1:]
                with torch.no_grad():
                    y = venc(px.to("neuron", dtype), idx.to("neuron"), wts.to("neuron"), cos.to("neuron"),
                             sin.to("neuron"), valid.to("neuron"))
                conn.send(("ok", y.to("cpu").float()))
            elif msg[0] == "mtp":
                conn.send(("ok", stage.mtp_logits(*msg[1:])))
            elif msg[0] == "reset_batch":
                stage.reset_batch(msg[1], msg[2])
                conn.send(("ok",))
            elif msg[0] == "insert":
                stage.insert(msg[1])
                conn.send(("ok",))
            elif msg[0] == "run_batch":
                conn.send(("ok", stage.run_batch(*msg[1:])))
            elif msg[0] == "batch_next":
                conn.send(("ok", stage.batch_next()))
            elif msg[0] == "rollback":
                stage.rollback()
                conn.send(("ok",))
            elif msg[0] == "layer_ms":
                conn.send(("ok", stage.layer_ms))
            elif msg[0] == "logits":
                conn.send(("ok", stage.logits(msg[1])))
            elif msg[0] == "mem":
                import torch_neuronx as tn
                conn.send(("ok", (tn.memory_allocated(), tn.memory_reserved())))
            elif msg[0] == "stop":
                conn.send(("ok",))
                return
        except Exception:  # noqa: BLE001
            import traceback
            conn.send(("error", traceback.format_exc()))


def _configs(model_dir):
    import json
    from transformers.models.qwen4_moe.configuration_qwen4_moe import Qwen4MoeTextConfig
    hf_cfg = Qwen4MoeTextConfig(**json.loads((model_dir / "config.json").read_text())["text_config"])
    hf_cfg._attn_implementation = "eager"
    return hf_cfg, qn.Qwen4TextConfig.from_hf(hf_cfg)


class Remote:
    def __init__(self, ctx, core, layer_ids, model_dir, dtype_name, compile_, with_head=False, with_vision=False,
                 with_mtp=False):
        self.conn, child = ctx.Pipe()
        self.head, self.mtp = with_head, with_mtp
        self.proc = ctx.Process(target=_worker, args=(core, layer_ids, child, model_dir, dtype_name, compile_,
                                                      with_head, with_vision, with_mtp),
                                daemon=True)
        # the core must be fixed before the child imports torch (torch may autoload torch_neuronx)
        prev = os.environ.get("NEURON_RT_VISIBLE_CORES")
        os.environ["NEURON_RT_VISIBLE_CORES"] = str(core)
        try:
            self.proc.start()
        finally:
            if prev is None:
                os.environ.pop("NEURON_RT_VISIBLE_CORES", None)
            else:
                os.environ["NEURON_RT_VISIBLE_CORES"] = prev
        self.core, self.layer_ids = core, layer_ids

    def call(self, *msg):
        self.conn.send(msg)
        r = self.conn.recv()
        if r[0] == "error":
            raise RuntimeError(f"core {self.core} layers {self.layer_ids}: {r[1]}")
        return r[1] if len(r) > 1 else None

    def wait_ready(self):
        r = self.conn.recv()
        if r[0] == "error":
            raise RuntimeError(f"core {self.core}: {r[1]}")

    def reset(self, lmax):
        self.call("reset", lmax)

    def run(self, x, p0, rpos, valid, emb, dense=False):
        return self.call("run", x, p0, rpos, valid, emb, dense)

    def logits(self, pos):
        return self.call("logits", pos)

    def vision(self, *x):
        return self.call("vision", *x)

    def mtp_logits(self, next_emb, nvalid, idx):
        return self.call("mtp", next_emb, nvalid, idx)

    def rollback(self):
        self.call("rollback")

    def reset_batch(self, slots, lmax):
        self.call("reset_batch", slots, lmax)

    def insert(self, slot):
        self.call("insert", slot)

    def run_batch(self, x, p0, rpos, valid, emb, dense=False):
        return self.call("run_batch", x, p0, rpos, valid, emb, dense)

    def batch_next(self):
        return self.call("batch_next")


def split_layers(n_layers: int, n_cores: int):
    per, extra = divmod(n_layers, n_cores)
    out, i = [], 0
    for k in range(n_cores):
        n = per + (1 if k < extra else 0)
        out.append(list(range(i, i + n)))
        i += n
    return [o for o in out if o]


class Engine:
    """Drives the stages for one sequence at a time. Host side: embeddings and n-gram rows; the final mixer and
    lm_head run on the last stage's device (Head) by default, or on the host in fp32 with --no-device-head."""

    def __init__(self, c: qn.Qwen4TextConfig, stages: list, embed, ple_rows, ple_tables, mixer, lm_head,
                 dtype=torch.bfloat16, chunks=CHUNKS):
        self.c, self.stages, self.embed, self.ple_rows, self.ple_tables = c, stages, embed, ple_rows, ple_tables
        self.mixer, self.lm_head, self.dtype, self.chunks = mixer, lm_head, dtype, chunks
        self.tokens: list = []
        self.rope_delta = 0  # rotary position - token index after images / video
        self.lmax = 0
        self.dense = True  # short contexts (<= the QSA budget) take the exact dense attention path
        self.mtp_on = False

    def reset(self, lmax: int):
        self.tokens, self.lmax, self.rope_delta = [], lmax, 0
        for s in self.stages:
            s.reset(lmax)

    @torch.no_grad()
    def push(self, new: list, keep: str = "last", rpos=None, visual=None):
        """Feed tokens; returns host mixer outputs (fp32) of the new positions: all [n, H] (keep="all") or the last
        [1, H]. With the head on the last stage, keep="last" returns None: next_logits reads the device instead, and
        the host mixer (~1-2 ms per decode step) is skipped.
        Images / video (qwen4_vision.Prompt): rpos [3, 1, n] M-RoPE positions of the new tokens (default token
        index + rope_delta; given, it sets rope_delta for later tokens); visual (mask [1, n] bool, features [N, H]):
        the vision encoder's outputs replace the embeddings of the pad tokens, in order."""
        p0 = len(self.tokens)
        if rpos is None:
            rpos = (torch.arange(p0, p0 + len(new)) + self.rope_delta)[None, None].expand(3, 1, len(new))
        else:
            self.rope_delta = int(rpos.max()) + 1 - (p0 + len(new))
        vmask, feats = visual if visual is not None else (torch.zeros(1, len(new), dtype=torch.bool), None)
        outs = []
        i, used = 0, 0
        last_on_host = not getattr(self.stages[-1], "head", None)
        while i < len(new):
            n = 1 if len(new) - i == 1 and self.tokens else min(len(new) - i, self.chunks[-1])
            m = vmask[:, i:i + n]
            k = int(m.sum())
            vis = (m, feats[used:used + k]) if k else None
            used += k
            outs.append(self._chunk(new[i:i + n], keep == "all" or (last_on_host and i + n == len(new)),
                                    rpos[..., i:i + n], vis))
            if self.mtp_on and i + n < len(new):  # the MTP head follows the trunk chunk by chunk
                self.mtp_step(new[i + 1:i + n + 1], n - 1)
            i += n
        if keep == "all":
            return torch.cat([o for o in outs if o is not None], 0)
        return outs[-1][-1:] if last_on_host else None

    def _chunk(self, toks: list, want: bool, rpos, vis=None):
        p0, n = len(self.tokens), len(toks)
        if p0 + n > self.lmax:
            raise ValueError(f"sequence of {p0 + n} tokens over the cache size {self.lmax}")
        t_in = _t.perf_counter()
        t = n if n <= 2 else next(b for b in self.chunks if b >= n)  # 1: decode, 2: speculative check
        self.tokens.extend(toks)
        ids = torch.tensor([toks + [int(self.c.eos_token_id)] * (t - n)])
        valid = (torch.arange(t) < n).float()[None]
        x = self.embed[ids].to(self.dtype)
        if vis is not None:
            m = torch.cat([vis[0], torch.zeros(1, t - n, dtype=torch.bool)], 1)
            x = x.masked_scatter(m[..., None].expand_as(x), vis[1].to(self.dtype))
        x = x.repeat(1, 1, self.c.hc_count)
        if t > n:  # padding positions: any value (never attended); continue the last one
            rpos = torch.cat([rpos, rpos[..., -1:].expand(3, 1, t - n)], -1)
        hist = torch.tensor([self.tokens], dtype=torch.long)
        ng = qn.ngram_ids(hist, torch.ones_like(hist), self.ple_tables)[:, p0:]
        ng = torch.cat([ng, ng[:, -1:].expand(1, t - n, ng.shape[-1])], 1) if t > n else ng
        emb = self.ple_rows(ng.long()).flatten(-2).to(self.dtype)
        t_pre = _t.perf_counter()
        dense = self.dense and p0 + n <= self.c.indexer_budget
        times = []
        for s in self.stages:
            t0 = _t.perf_counter()
            x = s.run(x, p0, rpos, valid, emb, dense)
            times.append(_t.perf_counter() - t0)
        self.last_stage_s = times
        self.last_n = n
        self.last_host_pre_s = t_pre - t_in
        if not want:
            self.last_host_post_s = 0.0
            return None
        t1 = _t.perf_counter()
        h = self.mixer(x[:, :n].float())[0]
        self.last_host_post_s = _t.perf_counter() - t1
        return h

    def logits(self, h):
        return F.linear(h.float(), self.lm_head)

    def next_logits(self, h):
        """Logits of the last pushed position: on the last stage's device when it has the head, else on the host."""
        last = self.stages[-1]
        if getattr(last, "head", None):
            return last.logits(self.last_n - 1)
        return self.logits(h)[-1]

    def mtp_step(self, next_ids: list, idx: int):
        """Run the MTP head over the first len(next_ids) slots of the last trunk chunk (next_ids: the token after each
        slot) and return its logits at slot idx: the guess for the token two after that slot."""
        e = self.embed[torch.tensor([next_ids])]
        return self.stages[-1].mtp_logits(e, len(next_ids), idx)

    def generate(self, prompt: list, max_new: int, eos=(), on_token=None, rpos=None, visual=None, mtp=False):
        """Greedy generation. mtp=True: speculative decoding with the MTP head (needs the head and the MTP head on the
        last stage): each step checks one guessed token; the output is the greedy output (up to rounding of the
        T = 2 check chunk vs T = 1 steps). Returns (tokens, logits per token [n, V]); with mtp, self.mtp_stats."""
        if mtp:
            return self._generate_mtp(prompt, max_new, eos, on_token, rpos, visual)
        h = self.push(prompt, rpos=rpos, visual=visual)
        out, logits_all = [], []
        for _ in range(max_new):
            lg = self.next_logits(h)
            logits_all.append(lg)
            nxt = int(lg.argmax())
            out.append(nxt)
            if on_token is not None:
                on_token(nxt)
            if nxt in eos or len(self.tokens) >= self.lmax:
                break
            h = self.push([nxt])
        return out, torch.stack(logits_all)

    def _generate_mtp(self, prompt, max_new, eos, on_token, rpos, visual):
        last = self.stages[-1]
        if not (getattr(last, "head", None) and getattr(last, "mtp", None)):
            raise ValueError("speculative decoding needs the head and the MTP head on the last stage")
        self.mtp_on = True
        try:
            self.push(prompt, rpos=rpos, visual=visual)
        finally:
            self.mtp_on = False
        out, logits_all = [], []
        stats = {"steps": 0, "accepted": 0}
        self.mtp_stats = stats

        def emit(tok, lg):
            out.append(tok)
            logits_all.append(lg)
            if on_token is not None:
                on_token(tok)
            return tok in eos or len(out) >= max_new

        lg = last.logits(self.last_n - 1)
        x1 = int(lg.argmax())
        if emit(x1, lg):
            return out, torch.stack(logits_all)
        n = self.last_n
        draft = int(self.mtp_step(prompt[len(prompt) - n + 1:] + [x1], n - 1).argmax())
        while len(self.tokens) + 2 <= self.lmax:
            self.push([x1, draft])
            l1, l2 = last.logits(0), last.logits(1)
            y1, y2 = int(l1.argmax()), int(l2.argmax())
            stats["steps"] += 1
            if y1 == draft:
                stats["accepted"] += 1
                if emit(y1, l1) or emit(y2, l2):
                    break
                draft = int(self.mtp_step([y1, y2], 1).argmax())
                x1 = y2
            else:
                for s in self.stages:
                    s.rollback()
                self.tokens.pop()
                if emit(y1, l1):
                    break
                draft = int(self.mtp_step([y1], 0).argmax())
                x1 = y1
        return out, torch.stack(logits_all)

    @torch.no_grad()
    def serve(self, requests: list, max_new: int, slots: int, eos=(), lmax: Optional[int] = None):
        """Greedy answers to many requests, `slots` at a time (simple batching). Each request ({"id", "ids", optional
        "rpos", "visual"} as for push) is prefilled alone with the one-sequence graphs and its state copied into a
        free slot; then every busy slot advances by one token per batched decode step, and a finished request frees
        its slot for the next one at once. Needs the head on the last stage. Returns ({id: {"tokens", "ttft_s",
        "done_s"}}, stats); times are seconds from the start of serve."""
        last = self.stages[-1]
        if not getattr(last, "head", None):
            raise ValueError("serve needs the head on the last stage")
        lmax = lmax or self.lmax
        for s_ in self.stages:
            s_.reset_batch(slots, lmax)
        queue, active, results = list(requests), {}, {}
        stats = {"slots": slots, "steps": 0, "step_s": [], "busy": [], "prefill_s": 0.0}
        t_start = _t.perf_counter()
        pad = int(self.c.eos_token_id)

        def finish(v):
            results[v["req"]["id"]] = {"tokens": v["out"], "ttft_s": v["ttft"], "done_s": _t.perf_counter() - t_start}

        while queue or active:
            for slot in range(slots):
                if slot in active or not queue:
                    continue
                r = queue.pop(0)
                t0 = _t.perf_counter()
                self.reset(lmax)
                self.push(r["ids"], rpos=r.get("rpos"), visual=r.get("visual"))
                first = int(self.next_logits(None).argmax())
                for s_ in self.stages:
                    s_.insert(slot)
                stats["prefill_s"] += _t.perf_counter() - t0
                v = {"req": r, "tokens": list(self.tokens), "out": [first], "delta": self.rope_delta,
                     "ttft": _t.perf_counter() - t_start}
                if first in eos or max_new <= 1 or len(v["tokens"]) + 1 > lmax:
                    finish(v)
                else:
                    active[slot] = v
            if not active:
                continue
            t0 = _t.perf_counter()
            feed = [active[k]["out"][-1] if k in active else pad for k in range(slots)]
            p0 = torch.tensor([len(active[k]["tokens"]) if k in active else 0 for k in range(slots)])
            delta = torch.tensor([active[k]["delta"] if k in active else 0 for k in range(slots)])
            rpos = (p0 + delta)[None, :, None].expand(3, slots, 1)
            valid = torch.tensor([[1.0] if k in active else [0.0] for k in range(slots)])
            x = self.embed[torch.tensor(feed)[:, None]].to(self.dtype).repeat(1, 1, self.c.hc_count)
            ngs = []
            for k in range(slots):
                hist = torch.tensor([(active[k]["tokens"] if k in active else []) + [feed[k]]], dtype=torch.long)
                ngs.append(qn.ngram_ids(hist, torch.ones_like(hist), self.ple_tables)[:, -1:])
            emb = self.ple_rows(torch.cat(ngs, 0).long()).flatten(-2).to(self.dtype)
            dense = self.dense and all(len(v["tokens"]) + 1 <= self.c.indexer_budget for v in active.values())
            for s_ in self.stages:
                x = s_.run_batch(x, p0, rpos, valid, emb, dense)
            nxt = last.batch_next().tolist()
            stats["steps"] += 1
            stats["busy"].append(len(active))
            for k in list(active):
                v = active[k]
                v["tokens"].append(feed[k])
                v["out"].append(int(nxt[k]))
                if v["out"][-1] in eos or len(v["out"]) >= max_new or len(v["tokens"]) + 1 > lmax:
                    finish(v)
                    del active[k]
            stats["step_s"].append(_t.perf_counter() - t0)
        stats["wall_s"] = _t.perf_counter() - t_start
        stats["new_tokens"] = sum(len(v["tokens"]) for v in results.values())
        return results, stats
