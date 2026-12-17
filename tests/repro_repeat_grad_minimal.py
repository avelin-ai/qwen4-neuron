"""Minimal reproduction (no code from this repository): a wrong gradient through repeat_interleave on a NeuronCore.

    NKI_ENABLE_TRACE_CACHE=0 NEURON_RT_VISIBLE_CORES=0 python tests/repro_repeat_grad_minimal.py

Grouped heads (2 key heads repeated to 4), then transpose, l2-normalised k, causal q k^T, times v. Gradients from
torch.compile(backend="neuron") are compared with CPU eager. With repeat_interleave the k gradient is wrong:
relative error 0.74, 8.8e4 and 6.5e4 for seeds 0-2 (torch-neuronx 2.14.3.1, neuronx-cc 2.29.16866, trn1.2xlarge).
The same function with the repeat written as unbind + stack matches the CPU to ~4e-7, and on CPU both variants pass
float64 gradcheck. Exits 1 if the repeat_interleave variant is wrong.
"""
import sys

import torch
import torch_neuronx  # noqa: F401


def f(q, k, v, rep):  # q, k [B, T, 2, D]; v [B, T, 4, D]
    q, k = (rep(x).transpose(1, 2).contiguous() for x in (q, k))
    k = k * torch.rsqrt((k * k).sum(-1, keepdim=True) + 1e-6)
    return ((q @ k.transpose(-1, -2)).tril() @ v.transpose(1, 2)).transpose(1, 2)


VARIANTS = {"repeat_interleave": lambda x: x.repeat_interleave(2, dim=2),
            "unbind_stack": lambda x: torch.stack([p for p in x.unbind(2) for _ in range(2)], 2)}


def grads(rep, dev, seed):
    g = torch.Generator().manual_seed(seed)
    xs = [torch.randn(s, generator=g) for s in [(2, 128, 2, 16), (2, 128, 2, 16), (2, 128, 4, 16)]]
    ct = torch.randn(2, 128, 4, 16, generator=g)
    ins = [x.to(dev).requires_grad_(True) for x in xs]
    fn = (lambda *a: f(*a, rep))
    if dev != "cpu":
        fn = torch.compile(fn, backend="neuron", dynamic=False)
    (fn(*ins) * ct.to(dev)).sum().backward()
    return [x.grad.cpu() for x in ins]


bad = False
for seed in range(3):
    for name, rep in VARIANTS.items():
        c, d = grads(rep, "cpu", seed), grads(rep, "neuron", seed)
        rel = [float((a - b).abs().max() / b.abs().max()) for a, b in zip(d, c)]
        print(f"seed {seed} {name:18s} rel. error of grad q, k, v: " + ", ".join(f"{r:.1e}" for r in rel), flush=True)
        bad |= name == "repeat_interleave" and max(rel) > 1e-3
print("REPRODUCED: wrong gradient with repeat_interleave" if bad else "not reproduced")
sys.exit(1 if bad else 0)
