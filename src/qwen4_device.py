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
  * attention: key / value caches [1, kvH, Lmax, D] and raw indexer keys [1, Lmax, d], written at p0 .. p0+T-1 by a
    gather + where (no scatter); QSA over the cache by index lists (qn.qsa_attend), causal by position, so cache rows
    past the current token are never read;
  * PLE: its gated conv input, last (K-1) * dilation positions.
A prompt longer than 2048 tokens is fed in 2048-token chunks (chunked prefill); a decode step is a chunk with T = 1.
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
    """full [B, C, P]: the n columns starting at tensor index `start` (gather, static shape)."""
    idx = (start + torch.arange(n, device=full.device)).view(1, 1, n).expand(full.shape[0], full.shape[1], n)
    return full.gather(-1, idx)


def _conv_state(x, weight, prev, dilation, nvalid):
    """Causal depthwise conv of x [B, C, T] continuing `prev` [B, C, n]; returns (pre-activation [B, C, T], the
    conv input of the last n valid positions)."""
    n = prev.shape[-1]
    full = torch.cat([prev.to(x.dtype), x], dim=-1)
    t, k = x.shape[-1], weight.shape[-1]
    fw, wf = full.float(), weight.float()  # the taps in fp32 (bf16 on the device)
    out = sum(fw[..., j * dilation: j * dilation + t] * wf[:, j:j + 1] for j in range(k))
    return out.to(x.dtype), _tail(full, nvalid, n)


def _cache_write(cache, new, p0, dim: int):
    """cache with positions p0 .. p0+T-1 along `dim` replaced by `new` (T along dim)."""
    L, t = cache.shape[dim], new.shape[dim]
    rel = torch.arange(L, device=cache.device) - p0
    inwin = (rel >= 0) & (rel < t)
    shape = [1] * cache.dim()
    shape[dim] = L
    idx = rel.clamp(0, t - 1).view(shape).expand(*[cache.shape[i] if i != dim else L for i in range(cache.dim())])
    return torch.where(inwin.view(shape), new.gather(dim, idx), cache)


def gdn_chunk(m: qn.GatedDeltaNet, x, valid, nvalid, conv, rec):
    c = m.c
    b, t, _ = x.shape
    x = (x * valid[:, :, None]).to(x.dtype)
    qkv, conv = _conv_state(m.in_proj_qkv(x).transpose(1, 2), m.conv1d.weight.squeeze(1), conv, 1, nvalid)
    qkv = qn.ACT[c.hidden_act](qkv).to(x.dtype).transpose(1, 2)
    q, k, v = torch.split(qkv, [m.key_dim, m.key_dim, m.value_dim], dim=-1)
    q = q.reshape(b, t, -1, c.linear_key_head_dim)
    k = k.reshape(b, t, -1, c.linear_key_head_dim)
    v = v.reshape(b, t, -1, c.linear_value_head_dim)
    z = m.in_proj_z(x).reshape(b, t, -1, c.linear_value_head_dim)
    vm = valid[:, :, None].float()
    beta = m.in_proj_b(x).sigmoid() * vm.to(x.dtype)
    g = -m.A_log.float().exp() * F.softplus(m.in_proj_a(x).float() + m.dt_bias) * vm
    if t == 1:
        o, rec = qg.recurrent_gated_delta_step(q, k, v, g, beta, rec)
    else:
        o, rec = qn.chunk_gated_delta_rule(q, k, v, g, beta, initial_state=rec, return_state=True)
    o = m.norm(o.reshape(-1, c.linear_value_head_dim), z.reshape(-1, c.linear_value_head_dim))
    return m.out_proj(o.reshape(b, t, -1)), conv, rec


def attn_chunk(m: qn.Attention, x, p0, kc, vc, ikc, dense: bool = False):
    c = m.c
    b, t, _ = x.shape
    qpos = p0 + torch.arange(t, device=x.device)
    cos, sin = qn.rope_cos_sin(c, qpos[None], x.dtype)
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
        allow = torch.arange(dl, device=x.device)[None, :] <= qpos[:, None]
        s = s + torch.where(allow, 0.0, torch.finfo(s.dtype).min).to(s.dtype)
        p = torch.softmax(s, dim=-1, dtype=torch.float32).to(q.dtype)
        o = torch.matmul(p, vv.to(q.dtype)).transpose(1, 2).reshape(b, t, -1)
    else:
        o = qn.qsa_attend(ix, iq, qn.qsa_group_keys(ix, ikc), qpos, q, kc, vc, c.head_dim ** -0.5)
    return m.o_proj(o * torch.sigmoid(gate)), kc, vc, ikc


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
    out, conv = _conv_state(gv_normed.transpose(1, 2), m.conv1d.weight.squeeze(1), conv, c.ngram_size, nvalid)
    return (gv + F.silu(out).to(gv_normed.dtype).transpose(1, 2)).to(x.dtype), conv


class ChunkLayer(torch.nn.Module):
    """One decoder layer as a pure function of (x, p0, valid, emb, *state) -> (y, *state)."""

    def __init__(self, layer: qn.DecoderLayer):
        super().__init__()
        self.layer = layer

    def forward(self, x, p0, valid, emb, dense: bool, *st):
        L = self.layer
        nvalid = valid.sum().to(torch.int64)
        st = list(st)
        if L.ple is not None:
            y, st[-1] = ple_chunk(L.ple, x, emb, valid, nvalid, st[-1])
            x = x + y
        h, res, inj = L.attn_hyper_connection(x)
        if L.layer_type == "linear_attention":
            h, st[0], st[1] = gdn_chunk(L.linear_attn, h, valid, nvalid, st[0], st[1])
        else:
            h, st[0], st[1], st[2] = attn_chunk(L.self_attn, h, p0, st[0], st[1], st[2], dense)
        x = res + (h.unsqueeze(-2) * inj.unsqueeze(-1)).flatten(-2)
        h, res, inj = L.mlp_hyper_connection(x)
        h = L.mlp(h, valid)
        return (res + (h.unsqueeze(-2) * inj.unsqueeze(-1)).flatten(-2), *st)


def new_state(layer: qn.DecoderLayer, lmax: int, dtype, device):
    c = layer.ple.c if layer.ple is not None else (layer.linear_attn.c if layer.layer_type == "linear_attention"
                                                    else layer.self_attn.c)
    if layer.layer_type == "linear_attention":
        m = layer.linear_attn
        conv_dim = 2 * m.key_dim + m.value_dim
        st = [torch.zeros(1, conv_dim, c.linear_conv_kernel_dim - 1, dtype=dtype, device=device),
              torch.zeros(1, c.linear_num_value_heads, c.linear_key_head_dim, c.linear_value_head_dim,
                          dtype=torch.float32, device=device)]
    else:
        st = [torch.zeros(1, c.num_key_value_heads, lmax, c.head_dim, dtype=dtype, device=device),
              torch.zeros(1, c.num_key_value_heads, lmax, c.head_dim, dtype=dtype, device=device),
              torch.zeros(1, lmax, c.indexer_head_dim, dtype=dtype, device=device)]
    if layer.ple is not None:
        hc = c.hidden_size * c.hc_count
        st.append(torch.zeros(1, hc, (c.ple_conv_kernel_size - 1) * c.ngram_size, dtype=dtype, device=device))
    return st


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


class Stage:
    """Layers resident on one device; their states for the current sequence."""

    def __init__(self, layers: dict, device: str, dtype, compile_: bool, head: "Head | None" = None):
        self.layers, self.device, self.dtype = layers, device, dtype
        self.head = None
        if head is not None:
            head = head.to(device, dtype)
            self.head = torch.compile(head, backend="neuron", dynamic=False) if compile_ else head
        self.last_x = None
        self.fns = {}
        for i, layer in layers.items():
            layer.mlp.experts.gather_below = 64
            layer.mlp.experts.dispatch = os.environ.get("QWEN4_MOE_DISPATCH", "blocks")
            layer.mlp.capacity = "host" if device != "cpu" else "auto"
            fn = ChunkLayer(layer).to(device)
            self.fns[i] = torch.compile(fn, backend="neuron", dynamic=False, fullgraph=False) if compile_ else fn
        self.state = {}

    def reset(self, lmax: int):
        self.state = {i: new_state(l, lmax, self.dtype, self.device) for i, l in self.layers.items()}

    @torch.no_grad()
    def run(self, x, p0: int, valid, emb, dense: bool = False):
        dv = self.device
        x, valid = x.to(dv, self.dtype), valid.to(dv, self.dtype)
        p0t = torch.tensor(p0, dtype=torch.int64).to(dv)
        prof = os.environ.get("QWEN4_PROFILE") == "1"
        self.layer_ms = {}
        for i in sorted(self.layers):
            t0 = _t.perf_counter()
            e = emb.to(dv, self.dtype) if (emb is not None and self.layers[i].ple is not None) else None
            out = self.fns[i](x, p0t, valid, e, dense, *self.state[i])
            x, self.state[i] = out[0], list(out[1:])
            if prof:  # sync: wait for this layer's result
                float(x[0, 0, 0].to("cpu"))
                self.layer_ms[i] = round(1000 * (_t.perf_counter() - t0), 2)
        self.last_x = x
        return x.to("cpu")

    @torch.no_grad()
    def logits(self, pos: int):
        return self.head(self.last_x, torch.tensor([pos], dtype=torch.int64).to(self.device)).to("cpu")


# ------------------------------------------------------------------------------------------- worker processes (spawn)
def _worker(core: int, layer_ids: list, conn, model_dir: str, dtype_name: str, compile_: bool, with_head: bool):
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
        stage = Stage(layers, "neuron", dtype, compile_, head)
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
                _, x, p0, valid, emb, dense = msg
                conn.send(("ok", stage.run(x, p0, valid, emb, dense)))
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
    def __init__(self, ctx, core, layer_ids, model_dir, dtype_name, compile_, with_head=False):
        self.conn, child = ctx.Pipe()
        self.head = with_head
        self.proc = ctx.Process(target=_worker, args=(core, layer_ids, child, model_dir, dtype_name, compile_,
                                                      with_head),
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

    def run(self, x, p0, valid, emb, dense=False):
        return self.call("run", x, p0, valid, emb, dense)

    def logits(self, pos):
        return self.call("logits", pos)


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
        self.lmax = 0
        self.dense = True  # short contexts (<= the QSA budget) take the exact dense attention path

    def reset(self, lmax: int):
        self.tokens, self.lmax = [], lmax
        for s in self.stages:
            s.reset(lmax)

    @torch.no_grad()
    def push(self, new: list, keep: str = "last"):
        """Feed tokens; returns host mixer outputs (fp32) of the new positions: all [n, H] (keep="all") or the last
        [1, H]. With the head on the last stage, keep="last" returns None: next_logits reads the device instead, and
        the host mixer (~1-2 ms per decode step) is skipped."""
        outs = []
        i = 0
        last_on_host = not getattr(self.stages[-1], "head", None)
        while i < len(new):
            n = 1 if len(new) - i == 1 and self.tokens else min(len(new) - i, self.chunks[-1])
            outs.append(self._chunk(new[i:i + n], keep == "all" or (last_on_host and i + n == len(new))))
            i += n
        if keep == "all":
            return torch.cat([o for o in outs if o is not None], 0)
        return outs[-1][-1:] if last_on_host else None

    def _chunk(self, toks: list, want: bool):
        p0, n = len(self.tokens), len(toks)
        if p0 + n > self.lmax:
            raise ValueError(f"sequence of {p0 + n} tokens over the cache size {self.lmax}")
        t_in = _t.perf_counter()
        t = 1 if n == 1 else next(b for b in self.chunks if b >= n)
        self.tokens.extend(toks)
        ids = torch.tensor([toks + [int(self.c.eos_token_id)] * (t - n)])
        valid = (torch.arange(t) < n).float()[None]
        x = self.embed[ids].to(self.dtype).repeat(1, 1, self.c.hc_count)
        hist = torch.tensor([self.tokens], dtype=torch.long)
        ng = qn.ngram_ids(hist, torch.ones_like(hist), self.ple_tables)[:, p0:]
        ng = torch.cat([ng, ng[:, -1:].expand(1, t - n, ng.shape[-1])], 1) if t > n else ng
        emb = self.ple_rows(ng.long()).flatten(-2).to(self.dtype)
        t_pre = _t.perf_counter()
        dense = self.dense and p0 + n <= self.c.indexer_budget
        times = []
        for s in self.stages:
            t0 = _t.perf_counter()
            x = s.run(x, p0, valid, emb, dense)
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

    def generate(self, prompt: list, max_new: int, eos=(), on_token=None):
        h = self.push(prompt)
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
