"""Gradient check on one NeuronCore: torch.compile(backend="neuron") vs CPU eager, one configuration per process
(pitfall 6 in the README). Needs a Neuron machine; run each configuration in a fresh process with NKI_ENABLE_TRACE_CACHE=0.

    NEURON_RT_VISIBLE_CORES=0 python tests/repro_gdn_grad_device.py --case gdr --rep repeat_interleave --seed 0
    options: --case gdr|mini --rep repeat_interleave|expand_reshape|matmul|unbind_stack|none
             --size small|real --seed N --wrt all|q

case gdr  = the port's chunk_gated_delta_rule (q, k, v, g, beta) with the key heads repeated by --rep;
case mini = a few-line function without the port: repeat -> transpose -> contiguous -> l2norm(k) -> q k^T tril -> @ v.
--rep none = no repeat (as many key heads as value heads).
--wrt q    = gradient w.r.t. q only (torch.autograd.grad), to separate "backward" from "many-output graph".
Prints one JSON line: forward rel. error and per-input gradient rel. error max|dev-cpu| / max|cpu|, plus where the
largest q-gradient error sits (head, position).
"""
import argparse
import json
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F

p = argparse.ArgumentParser()
p.add_argument("--case", required=True)
p.add_argument("--rep", required=True)
p.add_argument("--size", default="small")
p.add_argument("--seed", type=int, default=0)
p.add_argument("--wrt", default="all")
a = p.parse_args()
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import qwen4_neuron as qn  # noqa: E402
import torch_neuronx  # noqa: E402,F401


def rep_ri(x, r, dim):
    return x.repeat_interleave(r, dim=dim)


def rep_er(x, r, dim):
    s = list(x.shape)
    y = x.unsqueeze(dim + 1).expand(*s[:dim + 1], r, *s[dim + 1:])
    return y.reshape(*s[:dim], s[dim] * r, *s[dim + 1:])


def rep_mm(x, r, dim):
    h = x.shape[dim]
    e = torch.repeat_interleave(torch.eye(h, dtype=x.dtype, device=x.device), r, dim=1)
    return torch.movedim(torch.movedim(x, dim, -1) @ e, -1, dim)


def rep_us(x, r, dim):
    return torch.stack([q for q in torch.unbind(x, dim) for _ in range(r)], dim)


REPS = {"repeat_interleave": rep_ri, "expand_reshape": rep_er, "matmul": rep_mm, "unbind_stack": rep_us,
        "none": rep_us}
rep = REPS[a.rep]
qn.repeat_heads = lambda x, r, dim: x if r == 1 else rep(x, r, dim)

b, t, hk, hv, d = (2, 128, 2, 4, 16) if a.size == "small" else (1, 128, 16, 32, 128)
if a.rep == "none":
    hk = hv


def gdr(q, k, v, g, be):
    return qn.chunk_gated_delta_rule(q, k, v, -F.softplus(g), be.sigmoid())


def mini(q, k, v, g, be):
    r = hv // hk
    q, k = (qn.repeat_heads(x, r, 2).transpose(1, 2).contiguous() for x in (q, k))
    k = k * torch.rsqrt((k * k).sum(-1, keepdim=True) + 1e-6)
    att = (q @ k.transpose(-1, -2)).tril()
    return (att @ v.transpose(1, 2)).transpose(1, 2) + 0 * (g.sum() + be.sum())


fn = {"gdr": gdr, "mini": mini}[a.case]
gen = torch.Generator().manual_seed(a.seed)
xs = [torch.randn(s, generator=gen) for s in [(b, t, hk, d), (b, t, hk, d), (b, t, hv, d), (b, t, hv), (b, t, hv)]]
ct = None
res = {}
t0 = time.time()
for dev in ("cpu", "neuron"):
    ins = [x.clone().to(dev).requires_grad_(True) for x in xs]
    f = torch.compile(fn, backend="neuron", dynamic=False) if dev == "neuron" else fn
    y = f(*ins)
    if ct is None:
        ct = torch.randn(y.shape, generator=torch.Generator().manual_seed(1000 + a.seed))
    loss = (y * ct.to(dev)).sum()
    if a.wrt == "q":
        gr = list(torch.autograd.grad(loss, [ins[0]]))
    else:
        loss.backward()
        gr = [i.grad for i in ins]
    res[dev] = (y.detach().cpu(), [x.detach().cpu().clone() for x in gr])
(yc, gc), (yd, gd) = res["cpu"], res["neuron"]


def rel(x, y):
    return float((x - y).abs().max() / (y.abs().max() + 1e-12))


out = {"case": a.case, "rep": a.rep, "size": a.size, "shape": [b, t, hk, hv, d], "seed": a.seed, "wrt": a.wrt,
       "fwd": rel(yd, yc), "grads": [rel(x, y) for x, y in zip(gd, gc)], "max_abs_grad_cpu": [float(y.abs().max())
                                                                                              for y in gc],
       "seconds": round(time.time() - t0, 1)}
eq = (gd[0] - gc[0]).abs()  # [b, t, hk, d]
i = int(eq.argmax())
bi, ti, hi, di = (int(v) for v in torch.unravel_index(torch.tensor(i), eq.shape))
out["q_err_at"] = {"b": bi, "t": ti, "head": hi, "d": di, "per_head": [float(eq[:, :, h].max()) for h in range(hk)]}
print(json.dumps(out), flush=True)
