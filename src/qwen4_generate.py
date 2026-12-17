"""Text generation for the qwen4_neuron port: prefill + one-token steps with per-layer state.

The one-shot forward in qwen4_neuron runs a whole prompt once and keeps no state. Generation needs, per layer type:
  * GatedDeltaNet (30 of 40 layers): the recurrent state [B, Hv, Dk, Dv] (fp32) and the last K-1 inputs of the
    causal depthwise conv;
  * full attention (10 layers): keys and values of all past tokens, plus the raw indexer keys, from which the QSA
    compressed group keys are rebuilt for every step (mean over a group of 4 -> norm -> RoPE at the group start;
    cheap: [L, 128]);
  * PLE (layer index 1): the last (K-1) * dilation = 9 positions of its gated conv input; its n-gram ids are recomputed
    on the host from the token history (an n-gram looks back two tokens, ids are a pure function of the history);
  * MoE and hyper-connections are per token and stateless.

Every step function takes T >= 1 new tokens at positions p0 .. p0+T-1, so prefill is the same code as a step: the
prefill-vs-port check (`run` on a prompt == qwen4_neuron forward) and the step-vs-prefill check (one token at a time
== prefill of the whole text) together pin the cache logic. Batch 1, no padding (generation path); the module
parameters are the port's own (same names as the checkpoint), nothing in qwen4_neuron's one-shot graph changes.

QSA selection uses the port's tie rule (`QSAIndexer.zero_ties`, default "index"): zero-score groups by lowest index.
It equals transformers' own `select_topk_indices(..., deterministic=True)` (stable descending sort), which the
reference has but does not use by default (2026-12-15).
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import torch
import torch.nn.functional as F

import qwen4_neuron as qn


# ------------------------------------------------------------------------------------------------------------ state
@dataclass
class GenState:
    tokens: list = field(default_factory=list)   # host token history (for n-gram ids and positions)
    layers: dict = field(default_factory=dict)   # layer index -> dict of tensors
    rope_delta: int = 0  # rotary position - token index after images / video (their tokens share positions)

    @property
    def pos(self) -> int:
        return len(self.tokens)


def _conv_with_state(x, weight, prev, dilation: int = 1):
    """Causal depthwise conv of x [B, C, T] continuing from `prev` [B, C, (K-1)*dilation] (None = zeros, i.e. the
    left padding of qn.causal_depthwise_conv). Returns (pre-activation out [B, C, T], new prev)."""
    k = weight.shape[-1]
    n = (k - 1) * dilation
    if prev is None:
        prev = x.new_zeros(x.shape[0], x.shape[1], n)
    full = torch.cat([prev.to(x.dtype), x], dim=-1)
    # sum of K shifted products instead of F.conv1d: depthwise conv1d on CPU took 0.28 s per call for a 4-tap,
    # 1-token input with 8192 channels (2026-12-15); same math, summation order of the 4 taps differs (~1e-7)
    t, fw = x.shape[-1], full.to(weight.dtype)
    out = sum(fw[..., j * dilation: j * dilation + t] * weight[:, j:j + 1] for j in range(k))
    return out, full[..., full.shape[-1] - n:]


# --------------------------------------------------------------------------------------------------- GatedDeltaNet
def recurrent_gated_delta_step(q, k, v, g, beta, state):
    """One token of the gated delta rule (transformers `torch_recurrent_gated_delta_rule`, T = 1).
    q, k [B, 1, Hk, Dk]; v [B, 1, Hv, Dv]; g, beta [B, 1, Hv]; state fp32 [B, Hv, Dk, Dv]."""
    dt = q.dtype
    hk, hv = k.shape[2], v.shape[2]
    if hk != hv:
        q = qn.repeat_heads(q, hv // hk, 2)
        k = qn.repeat_heads(k, hv // hk, 2)
    q, k, v = (x[:, 0].float() for x in (q, k, v))              # [B, H, D]
    g, beta = g[:, 0].float(), beta[:, 0].float()               # [B, H]
    q, k = qn.l2norm(q), qn.l2norm(k)
    q = q * q.shape[-1] ** -0.5
    state = state * g.exp()[..., None, None]
    kv_mem = (state * k[..., None]).sum(-2)                     # [B, H, Dv]
    delta = (v - kv_mem) * beta[..., None]
    state = state + k[..., None] * delta[..., None, :]
    o = (state * q[..., None]).sum(-2)
    return o[:, None].to(dt), state


def gdn_run(m: qn.GatedDeltaNet, x, st: dict):
    c = m.c
    b, t, _ = x.shape
    qkv, st["conv"] = _conv_with_state(m.in_proj_qkv(x).transpose(1, 2), m.conv1d.weight.squeeze(1), st.get("conv"))
    qkv = qn.ACT[c.hidden_act](qkv).to(x.dtype).transpose(1, 2)
    q, k, v = torch.split(qkv, [m.key_dim, m.key_dim, m.value_dim], dim=-1)
    q = q.reshape(b, t, -1, c.linear_key_head_dim)
    k = k.reshape(b, t, -1, c.linear_key_head_dim)
    v = v.reshape(b, t, -1, c.linear_value_head_dim)
    z = m.in_proj_z(x).reshape(b, t, -1, c.linear_value_head_dim)
    beta = m.in_proj_b(x).sigmoid()
    g = -m.A_log.float().exp() * F.softplus(m.in_proj_a(x).float() + m.dt_bias)
    if t == 1 and "rec" in st:
        o, st["rec"] = recurrent_gated_delta_step(q, k, v, g, beta, st["rec"])
    else:
        o, st["rec"] = qn.chunk_gated_delta_rule(q, k, v, g, beta, initial_state=st.get("rec"), return_state=True)
    o = m.norm(o.reshape(-1, c.linear_value_head_dim), z.reshape(-1, c.linear_value_head_dim))
    return m.out_proj(o.reshape(b, t, -1))


# -------------------------------------------------------------------------------------------------------- attention
def qsa_mask(ix: qn.QSAIndexer, iq, ik_all, qpos, rpos_all=None):
    """QSA selection as a bool mask [B, 1, T, L] (the "mask" implementation; "gather" uses qn.qsa_attend).
    Queries `iq` [B, T, h, d] (normed, RoPE'd) at positions `qpos` [T] over raw indexer keys `ik_all` [B, L, d]."""
    g = ix.c.indexer_compress_ratio
    L = ik_all.shape[1]
    k = qn.qsa_group_keys(ix, ik_all, rpos_all)
    scores = torch.einsum("bqhd,bkd->bqhk", iq.float(), k.float()).relu().sum(-2) / math.sqrt(iq.shape[-1])
    sel, complete = qn.qsa_select(ix, scores, qpos)
    tok = sel.repeat_interleave(g, dim=-1)[..., :L]
    kpos = torch.arange(L, device=iq.device)[None, None, :]
    tail = (kpos >= complete * g) & (kpos <= qpos[None, :, None])
    return (tok | tail)[:, None]


def attn_run(m: qn.Attention, x, qpos, st: dict, rpos=None):
    """rpos [3, 1, T]: M-RoPE positions of the new tokens (default: the token index)."""
    c = m.c
    b, t, _ = x.shape
    rpos = qpos[None, None].expand(3, 1, t) if rpos is None else rpos
    st["rp"] = rpos if "rp" not in st else torch.cat([st["rp"], rpos], dim=-1)
    cos, sin = qn.rope_cos_sin(c, rpos, x.dtype)
    q, gate = m.q_proj(x).view(b, t, -1, 2 * c.head_dim).chunk(2, dim=-1)
    gate = gate.reshape(b, t, -1)
    q = m.q_norm(q).transpose(1, 2)
    k = m.k_norm(m.k_proj(x).view(b, t, -1, c.head_dim)).transpose(1, 2)
    v = m.v_proj(x).view(b, t, -1, c.head_dim).transpose(1, 2)
    q, k = qn.apply_rope(q, cos[:, None], sin[:, None]), qn.apply_rope(k, cos[:, None], sin[:, None])
    st["k"] = k if "k" not in st else torch.cat([st["k"], k], dim=2)
    st["v"] = v if "v" not in st else torch.cat([st["v"], v], dim=2)
    # indexer: query rows for the new tokens, raw keys appended to the history
    ix = m.indexer
    d = c.indexer_head_dim
    iq, ik = torch.split(ix.index_qk_proj(x), [c.indexer_n_heads * d, c.indexer_kv_heads * d], dim=-1)
    iq = qn.apply_rope(ix.q_layernorm(iq.reshape(b, t, -1, d)), cos[:, :, None], sin[:, :, None])
    ik = ik.reshape(b, t, d)
    st["ik"] = ik if "ik" not in st else torch.cat([st["ik"], ik], dim=1)
    if ix.impl == "gather":
        kgroups = qn.qsa_group_keys(ix, st["ik"], st["rp"])
        o = qn.qsa_attend(ix, iq, kgroups, qpos, q, st["k"], st["v"], c.head_dim ** -0.5)
        return m.o_proj(o * torch.sigmoid(gate))
    mask = qsa_mask(ix, iq, st["ik"], qpos, st["rp"])
    rep = c.num_attention_heads // c.num_key_value_heads
    kk, vv = qn.repeat_heads(st["k"], rep, 1), qn.repeat_heads(st["v"], rep, 1)
    s = torch.matmul(q, kk.transpose(2, 3)) * c.head_dim ** -0.5
    s = s + torch.where(mask, 0.0, torch.finfo(s.dtype).min).to(s.dtype)
    p = torch.softmax(s, dim=-1, dtype=torch.float32).to(q.dtype)
    o = torch.matmul(p, vv).transpose(1, 2).reshape(b, t, -1)
    return m.o_proj(o * torch.sigmoid(gate))


# -------------------------------------------------------------------------------------------------------------- PLE
def ple_run(m: qn.PLELayer, x, emb, st: dict):
    c = m.c
    key = m.norm_key(m.key_proj(emb)).unflatten(-1, (c.hc_count, c.hidden_size))
    value = m.value_proj(emb)
    query = m.norm_query(x).unflatten(-1, (c.hc_count, c.hidden_size))
    gate = (key * query).sum(-1, keepdim=True) / math.sqrt(c.hidden_size)
    gate = gate.abs().clamp_min(1e-6).sqrt() * gate.sign()
    gv = torch.sigmoid(gate) * value.unsqueeze(-2)
    gv_normed = m.norm_conv(gv.flatten(-2))
    gv = gv.flatten(-2)
    conv, st["conv"] = _conv_with_state(gv_normed.transpose(1, 2), m.conv1d.weight.squeeze(1), st.get("conv"),
                                        dilation=c.ngram_size)
    conv = F.silu(conv).to(gv_normed.dtype)
    return (gv + conv.transpose(1, 2)).to(x.dtype)


# ------------------------------------------------------------------------------------------------------------ model
def layer_run(layer: qn.DecoderLayer, x, qpos, emb, st: dict, rpos=None):
    if layer.ple is not None:
        x = x + ple_run(layer.ple, x, emb, st.setdefault("ple", {}))
    h, res, inj = layer.attn_hyper_connection(x)
    if layer.layer_type == "linear_attention":
        h = gdn_run(layer.linear_attn, h, st.setdefault("gdn", {}))
    else:
        h = attn_run(layer.self_attn, h, qpos, st.setdefault("attn", {}), rpos)
    x = res + (h.unsqueeze(-2) * inj.unsqueeze(-1)).flatten(-2)
    h, res, inj = layer.mlp_hyper_connection(x)
    h = layer.mlp(h, None)
    return res + (h.unsqueeze(-2) * inj.unsqueeze(-1)).flatten(-2)


@torch.no_grad()
def run(model: qn.Qwen4TextModel, new_ids, state: GenState, layer_hook=None, rpos=None, visual=None):
    """Push new tokens `new_ids` [1, T] through the model, continuing `state` (updated in place).
    rpos [3, 1, T]: M-RoPE positions of the new tokens (with images / video; qwen4_vision.rope_positions), default
    token index + state.rope_delta; it sets state.rope_delta for the tokens that follow. visual: (mask [1, T] bool,
    features [N, H]) replacing the embeddings of the image / video pads. Returns the readout hidden states [1, T, H]
    (mixer output; logits = lm_head of it)."""
    c = model.c
    t = new_ids.shape[1]
    p0 = state.pos
    qpos = torch.arange(p0, p0 + t, device=new_ids.device)
    if rpos is None:
        rpos = (qpos + state.rope_delta)[None, None].expand(3, 1, t)
    else:
        state.rope_delta = int(rpos.max()) + 1 - (p0 + t)
    state.tokens.extend(int(i) for i in new_ids[0])
    hist = torch.tensor([state.tokens], dtype=torch.long)
    x = model.embed_tokens(new_ids.long())
    if visual is not None:
        vm, feats = visual
        x = x.masked_scatter(vm[..., None].expand_as(x), feats.to(x.dtype))
    x = x.repeat(1, 1, c.hc_count)
    emb = None
    for i, layer in enumerate(model.layers):
        if layer.ple is not None:
            ng = qn.ngram_ids(hist, torch.ones_like(hist), layer.ple.tables)[:, p0:]
            emb = layer.ple.ngram_embedding(ng.long()).flatten(-2).to(x.dtype).to(x.device)
        x = layer_run(layer, x, qpos, emb, state.layers.setdefault(i, {}), rpos)
        if layer_hook is not None:
            layer_hook(i, x)
    return model.hyper_connection_mixer(x)


@torch.no_grad()
def generate(model, lm_head_weight, prompt_ids, max_new: int, eos_ids=(), on_token=None, rpos=None, visual=None):
    """Greedy generation (rpos / visual for prompts with images or video, see run). Returns (new token ids, per-step
    logits [steps, V] fp32, state)."""
    state = GenState()
    h = run(model, prompt_ids, state, rpos=rpos, visual=visual)
    out, logits_all = [], []
    for _ in range(max_new):
        logits = F.linear(h[:, -1].float(), lm_head_weight.float())[0]
        logits_all.append(logits)
        nxt = int(logits.argmax())
        out.append(nxt)
        if on_token is not None:
            on_token(nxt)
        if nxt in eos_ids:
            break
        h = run(model, torch.tensor([[nxt]], device=prompt_ids.device), state)
    return out, torch.stack(logits_all), state
