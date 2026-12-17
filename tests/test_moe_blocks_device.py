"""Block-sparse MoE dispatch on one NeuronCore against the CPU (random weights, real Qwen4 MoE sizes).

    NEURON_RT_VISIBLE_CORES=0 python tests/test_moe_blocks_device.py   (needs a Neuron machine; exits 1 on failure)
"""
import os, sys, time
from pathlib import Path
import torch
sys.path.insert(0, str(Path(__file__).parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import qwen4_neuron as qn
import torch_neuronx  # noqa: F401

c = qn.Qwen4TextConfig()
torch.manual_seed(0)
ex = qn.Experts(c)
with torch.no_grad():
    ex.gate_up_proj.normal_(0, 0.02); ex.down_proj.normal_(0, 0.02)
ex = ex.to(torch.bfloat16)


class M(torch.nn.Module):
    def __init__(self, ex):
        super().__init__(); self.ex = ex
    def forward(self, x, w, idx, act):
        return self.ex(x, w, idx, None, act)[0]


bad = []
for n in (512, 2048):
    x = torch.randn(n, c.hidden_size).to(torch.bfloat16)
    logits = torch.randn(n, c.num_experts)
    w, idx = torch.topk(torch.softmax(logits, -1), c.num_experts_per_tok, -1)
    act = torch.arange(n) < n - 37
    ex.dispatch = "capacity"
    ex_cpu = qn.Experts(c); ex_cpu.load_state_dict({k: v.float() for k, v in ex.state_dict().items()})
    ex_cpu.dispatch = "capacity"
    ref = ex_cpu(x.float(), w, idx, None, act)[0]
    ex.dispatch = "blocks"
    m = M(ex).to("neuron")
    f = torch.compile(m, backend="neuron", dynamic=False)
    dv = lambda t: t.to("neuron")
    for rep in range(2):
        t0 = time.time()
        y = f(dv(x), dv(w.to(torch.bfloat16)), dv(idx), dv(act)).to("cpu").float()
        dt = time.time() - t0
    print(n, "blocks on device vs cpu capacity fp32: max abs", float((y - ref).abs().max()), "ref max",
          float(ref.abs().max()), f"warm {dt * 1000:.1f} ms", flush=True)
    err = float((y - ref).abs().max())
    if not err < 5e-3:  # bf16 weights against fp32: observed 7.5e-4 (512) and 8.2e-4 (2048)
        bad.append((n, err))
print("PASS" if not bad else f"FAILED: {bad}")
sys.exit(1 if bad else 0)
