"""Chat with the real Qwen4-35B-A3B through the port (qwen4_generate) on a 32 GB machine, CPU, fp32 (slow, no accelerator).

Memory plan (2026-12-15): the checkpoint is 113.6 GB bf16; only the dense part lives in RAM.
  * dense weights (attention, GatedDeltaNet, shared experts, router, hyper-connections, embeddings, lm_head):
    ~2.8B parameters, ~11 GB in fp32;
  * routed experts (33B, 66 GB): read per step from the memory-mapped safetensors, only the experts the router picked
    (8 of 256 per layer per token, ~2 GB per decode step; the OS page cache keeps the hot ones);
  * n-gram table (20.5B, 41 GB): rows gathered from the memory-mapped shards (weights.MmapRows);
  * vision encoder (0.45B, 1.8 GB fp32), loaded when a prompt has images or video.

Modes:
  --prompt TEXT / --prompts FILE.jsonl ({"id", "prompt"}, optional "images": [paths], "video": {"frames": a directory
           of frame images, "fps": their rate}; paths relative to the jsonl): greedy answers, chat template with
           thinking off; the images / the video come before the text in the user message;
  --check: the step-vs-prefill check on real weights: after generating, one prefill over prompt + answer must give
           the same logits at every generated position as the one-token steps did.
Writes one JSON line per prompt to --out (answer text, token ids, timing, check).
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).parent))
import qwen4_neuron as qn  # noqa: E402
import qwen4_generate as qg  # noqa: E402
import qwen4_vision as qv  # noqa: E402
from weights import Weights, MmapRows, load_tokenizer  # noqa: E402

PREFIX = "model.language_model."
ROOT = Path(__file__).resolve().parents[1]


class LazyExperts(torch.nn.Module):
    """Experts read on demand from the memory-mapped checkpoint: only the experts that tokens were routed to."""

    def __init__(self, w: Weights, layer_prefix: str, dtype=torch.float32):
        super().__init__()
        self.gu_key, self.dn_key = layer_prefix + "mlp.experts.gate_up_proj", layer_prefix + "mlp.experts.down_proj"
        self.w, self.dtype = w, dtype
        self.reads = 0

    def _slice(self, key, e):
        f = self.w.map[key]
        if f not in self.w.handles:
            from safetensors import safe_open
            self.w.handles[f] = safe_open(str(self.w.dir / f), framework="pt")
        return self.w.handles[f].get_slice(key)[e].to(self.dtype)

    def forward(self, x, weights, idx, capacity=None, active=None):
        n, h = x.shape
        y = torch.zeros(n, h, dtype=self.dtype)
        xf = x.to(self.dtype)
        for e in torch.unique(idx).tolist():
            rows, slots = (idx == e).nonzero(as_tuple=True)
            gu, dn = self._slice(self.gu_key, e), self._slice(self.dn_key, e)
            self.reads += 1
            gate, up = (xf[rows] @ gu.T).chunk(2, dim=-1)
            out = (F.silu(gate) * up) @ dn.T
            y.index_add_(0, rows, out * weights[rows, slots].to(self.dtype)[:, None])
        return y.to(x.dtype), torch.zeros((), dtype=torch.long)


def load_model(model_dir: Path, dtype=torch.float32):
    cfg_all = json.loads((model_dir / "config.json").read_text())
    c = qn.Qwen4TextConfig.from_hf(cfg_all.get("text_config", cfg_all))
    with torch.device("meta"):
        model = qn.Qwen4TextModel(c)
    w = Weights(model_dir)
    skip = ("ngram_embedding.shard_", "mlp.experts.gate_up_proj", "mlp.experts.down_proj", ".ple_embedding.")
    state = {k[len(PREFIX):]: w.get(k, dtype) for k in w.map
             if k.startswith(PREFIX) and not any(s in k for s in skip)}
    missing, unexpected = model.load_state_dict(state, strict=False, assign=True)
    for i, layer in enumerate(model.layers):
        layer.mlp.experts = LazyExperts(w, f"{PREFIX}layers.{i}.", dtype)
        if layer.ple is not None:
            layer.ple.ngram_embedding = MmapRows(w, f"{PREFIX}layers.{i}.")
            layer.ple.tables = qn.NGramTables(c, c.ple_layer_ids.index(i + 1))  # host constants, not meta
    left = [k for k in missing if "experts" not in k and "ngram_embedding" not in k]
    assert not left and not unexpected, (left, unexpected)
    model.eval()
    lm_head = w.get("lm_head.weight", dtype)
    return model, lm_head, c


def multimodal_prompt(tok, it: dict, base: Path, vision: dict, model_dir):
    """Token ids, M-RoPE positions and visual embeddings of a prompt with images / video (qwen4_vision)."""
    if "enc" not in vision:
        vision["enc"] = qv.load_encoder(model_dir, torch.float32)
        vision["image"], vision["video"] = qv.processors(model_dir)
    enc = vision["enc"]
    p = qv.item_prompt(tok, it, base, vision["image"], vision["video"], enc.c.spatial_merge_size)
    with torch.no_grad():
        qv.encode_prompt(enc.c, lambda *x: enc(*x), p)
    return p


def reads(model):
    return sum(l.mlp.experts.reads for l in model.layers)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--prompt", action="append", default=[])
    ap.add_argument("--prompts", help="jsonl with id, prompt")
    ap.add_argument("--max-new", type=int, default=64)
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    items = [{"id": f"p{i}", "prompt": p} for i, p in enumerate(a.prompt)]
    if a.prompts:
        items += [json.loads(l) for l in Path(a.prompts).read_text().splitlines() if l.strip()]
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    done = {json.loads(l)["id"] for l in out.read_text().splitlines()} if out.exists() else set()

    t0 = time.time()
    model, lm_head, c = load_model(Path(a.model_dir))
    tok = load_tokenizer(a.model_dir)
    eos = {tok.convert_tokens_to_ids(s) for s in ("<|im_end|>", "<|endoftext|>")}
    base = Path(a.prompts).parent if a.prompts else Path(".")
    vision: dict = {}
    print(f"loaded in {time.time() - t0:.0f}s", flush=True)

    for it in items:
        if it["id"] in done:
            continue
        rpos = visual = p = None
        if it.get("images") or it.get("video"):
            p = multimodal_prompt(tok, it, base, vision, a.model_dir)
            ids, rpos, visual = p.ids, p.rpos, p.visual
        else:
            msgs = [{"role": "user", "content": it["prompt"]}]
            ids = tok.apply_chat_template(msgs, add_generation_prompt=True, tokenize=True, enable_thinking=False)
            ids = ids["input_ids"] if isinstance(ids, dict) or hasattr(ids, "keys") else ids
        prompt = torch.tensor([ids])
        r0, ts = reads(model), [time.time()]
        stamps = []
        toks, logits, st = qg.generate(model, lm_head, prompt, a.max_new, eos_ids=eos,
                                       on_token=lambda t: (stamps.append(time.time()),
                                                           print(tok.decode([t]), end="", flush=True)),
                                       rpos=rpos, visual=visual)
        print(flush=True)
        prefill_s = stamps[0] - ts[0]
        decode_s = (stamps[-1] - stamps[0]) / max(len(stamps) - 1, 1)
        rec = {"id": it["id"], "prompt": it["prompt"], "media": {k: it[k] for k in ("images", "video") if k in it},
               "prompt_tokens": len(ids), "answer": tok.decode(toks),
               "answer_ids": toks, "new_tokens": len(toks), "prefill_s": round(prefill_s, 2),
               "decode_s_per_token": round(decode_s, 2), "expert_reads": reads(model) - r0,
               "stopped_on_eos": bool(toks) and toks[-1] in eos}
        if a.check and len(toks) > 1:
            full = torch.tensor([ids + toks[:-1]])
            fpos, fvis = qv.continued(p, len(toks) - 1) if p is not None else (None, None)
            h = qg.run(model, full, qg.GenState(), rpos=fpos, visual=fvis)
            ref = F.linear(h[0, len(ids) - 1:].float(), lm_head.float())          # positions that predicted toks
            d = (ref - logits).abs()
            p_step, p_pre = logits.softmax(-1), ref.softmax(-1)
            rec["check"] = {"steps": len(toks), "max_abs_logit": float(d.max()),
                            "max_rel_logit": float((d.max(-1).values / ref.abs().max(-1).values).max()),
                            "max_abs_prob": float((p_step - p_pre).abs().max()),
                            "same_argmax": bool((ref.argmax(-1) == logits.argmax(-1)).all())}
            print("check:", rec["check"], flush=True)
        with out.open("a") as fh:
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
        print(json.dumps({k: rec[k] for k in ("id", "prompt_tokens", "new_tokens", "prefill_s",
                                              "decode_s_per_token", "expert_reads")}), flush=True)


if __name__ == "__main__":
    main()
