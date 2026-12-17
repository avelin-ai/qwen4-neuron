"""Qwen4-35B-A3B on AWS NeuronCores (Inferentia2 / Trainium), bf16: every decoder layer resident on a core.

    python src/run.py --model-dir /path/to/Qwen4-35B-A3B --cores 12 --tasks gen,bench --out-dir results/run

Tasks (--tasks, comma list):
  gen      greedy answers to --prompts (chat template, thinking off; items may carry "images" / "video", see
           chat_cpu.py; the vision encoder runs on the core of the second-to-last stage): answer, time to first
           token (including the vision encoder), decode s/token; with --mtp, speculative decoding with the MTP head
           (on the last core) and its acceptance rate;
           check: one prefill over prompt + answer on the device gives the same logits as the one-token steps;
           with --reference (a previous gen_answers.jsonl, e.g. from chat_cpu.py in fp32): common token prefix
  bench    batch-1 latency: time to first token by prompt length, decode ms/token by context (each point twice: the
           first run of a new shape includes compilation, the second is the warm number)
  batch    simple batching: the --prompts answered through --batch-slots slots at a time (Engine.serve): tokens per
           second over all requests, decode step time by the number of busy slots, time to first token; every
           answer compared with --reference (e.g. the gen answers of a run one at a time)
  profile  per-layer device time (synchronised after each layer) for prefill chunks of 512 and 2048 and one decode step
           (run it on its own: the sync slows the other tasks)
Prompt tokens for bench / profile are fixed pseudo-random ids (seed 0): latency does not depend on the text.
"""
from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
import random
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).parent))
import qwen4_neuron as qn  # noqa: E402
import qwen4_device as qd  # noqa: E402
import qwen4_vision as qv  # noqa: E402
import weights as wt  # noqa: E402

PREFIX = wt.PREFIX
ROOT = Path(__file__).resolve().parents[1]


def bench_tokens(n: int, vocab: int = 150000, seed: int = 0) -> list:
    r = random.Random(seed)
    return [r.randrange(1000, vocab) for _ in range(n)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--cores", type=int, default=12)
    ap.add_argument("--tasks", default="gen,bench")
    ap.add_argument("--lmax", type=int, default=4096, help="cache length for prompts up to lmax - 64 tokens")
    ap.add_argument("--long-lmax", type=int, default=32768, help="cache length for longer prompts")
    ap.add_argument("--prompts", default=str(ROOT / "prompts/demo.jsonl"))
    ap.add_argument("--reference", default="")
    ap.add_argument("--max-new", type=int, default=256)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--bench-lengths", default="128,512,2048,4000,8192,30958")
    ap.add_argument("--threads", type=int, default=16)
    ap.add_argument("--dtype", default="bf16", choices=("bf16", "fp32"), help="weights and activations on the cores")
    ap.add_argument("--no-device-head", dest="device_head", action="store_false",
                    help="final mixer + lm_head on the host in fp32 (slower: ~75 ms per token)")
    ap.add_argument("--no-vision", dest="vision", action="store_false", help="text only: no vision encoder")
    ap.add_argument("--mtp", action="store_true", help="gen: speculative decoding with the MTP head (needs the "
                                                       "device head)")
    ap.add_argument("--batch-slots", default="1,4,8")
    ap.add_argument("--save-logits", action="store_true", help="gen: save the step and one-shot logits (fp16) of "
                                                                 "each answer to logits_<id>.pt")
    ap.add_argument("--out-dir", default=str(ROOT / "results/run"))
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    mdir = Path(a.model_dir)
    hf_cfg, c = qd._configs(mdir)
    w = wt.Weights(mdir)
    t0 = time.time()

    if "profile" in a.tasks.split(","):
        if a.tasks != "profile":
            ap.error("run --tasks profile on its own: it adds a sync after every layer, which slows gen and bench")
        os.environ["QWEN4_PROFILE"] = "1"  # read by the workers at start: per-layer timing with a sync after each layer
    ctx = mp.get_context("spawn")
    groups = qd.split_layers(c.num_hidden_layers, a.cores)
    if a.mtp and not a.device_head:
        ap.error("--mtp needs the device head")
    vstage = max(len(groups) - 2, 0) if a.vision else -1
    stages = [qd.Remote(ctx, k, g, str(mdir), a.dtype, True, with_head=(k == len(groups) - 1 and a.device_head),
                        with_vision=(k == vstage), with_mtp=(a.mtp and k == len(groups) - 1))
              for k, g in enumerate(groups)]
    # host side while the workers load
    embed = w.get(PREFIX + "embed_tokens.weight")
    lm_head = w.get("lm_head.weight")
    mixer = qn.GatedResidual(c, use_combine=False)
    mixer.load_state_dict(w.prefix(PREFIX + "hyper_connection_mixer."))
    mixer.eval()
    ple_i = c.ple_layer_ids[0] - 1
    rows = wt.MmapRows(w, f"{PREFIX}layers.{ple_i}.ple.ple_embedding.")
    tables = qn.NGramTables(c, 0)
    for s in stages:
        s.wait_ready()
    print(f"workers ready: {len(stages)} cores, layers {groups}, {time.time() - t0:.0f}s", flush=True)
    eng = qd.Engine(c, stages, embed, rows, tables, mixer, lm_head)
    tok = wt.load_tokenizer(mdir)
    meta = {"dtype": a.dtype, "cores": len(stages), "layers": groups, "load_s": round(time.time() - t0, 1),
            "mtp": a.mtp, "vision_stage": vstage,
            "env": {k: os.environ.get(k) for k in ("QWEN4_MOE_DISPATCH", "QWEN4_PROFILE")}}

    procs, vcfg = None, None

    def build(it):
        """Token ids, M-RoPE positions, visual embeddings and vision-encoder seconds of a prompts-jsonl item."""
        nonlocal procs, vcfg
        if it.get("images") or it.get("video"):
            if vstage < 0:
                raise SystemExit(f"{it['id']}: images / video need the vision encoder (drop --no-vision)")
            procs = procs or qv.processors(mdir)
            vcfg = vcfg or qv.VisionConfig.from_hf(json.loads((mdir / "config.json").read_text())["vision_config"])
            p = qv.item_prompt(tok, it, Path(a.prompts).parent, *procs)
            tv = time.time()
            qv.encode_prompt(vcfg, stages[vstage].vision, p)
            return p, p.ids, p.rpos, p.visual, time.time() - tv
        ids = tok.apply_chat_template([{"role": "user", "content": it["prompt"]}], add_generation_prompt=True,
                                      tokenize=True, enable_thinking=False)
        return None, list(ids["input_ids"] if hasattr(ids, "keys") else ids), None, None, 0.0

    for task in a.tasks.split(","):
        if task == "gen":
            eos = {tok.convert_tokens_to_ids(s) for s in ("<|im_end|>", "<|endoftext|>")}
            items = [json.loads(l) for l in open(a.prompts) if l.strip()]
            refs = {j["id"]: j for j in map(json.loads, open(a.reference))} if a.reference else {}
            fo = open(out / "gen_answers.jsonl", "w")
            for it in items[: a.limit or None]:
                stamps = [time.time()]
                p, ids, rpos, visual, vision_s = build(it)
                eng.reset(a.lmax)
                toks, logits = eng.generate(ids, a.max_new, eos, on_token=lambda t: stamps.append(time.time()),
                                            rpos=rpos, visual=visual, mtp=a.mtp)
                mtp_stats = dict(eng.mtp_stats) if a.mtp else None
                ttft = stamps[1] - stamps[0]
                dec = (stamps[-1] - stamps[1]) / max(len(stamps) - 2, 1)
                eng.reset(a.lmax)
                fpos, fvis = qv.continued(p, len(toks) - 1) if p is not None else (None, None)
                h = eng.push(ids + toks[:-1], keep="all", rpos=fpos, visual=fvis)[len(ids) - 1:]
                full = eng.logits(h)
                d = (full - logits).abs()
                if a.save_logits:
                    torch.save({"ids": ids, "answer_ids": toks, "steps": logits.half(), "one_shot": full.half()},
                               out / f"logits_{it['id']}.pt")
                lt = refs.get(it["id"], {}).get("answer_ids", [])
                same = next((i for i, (x, y) in enumerate(zip(toks, lt)) if x != y), min(len(toks), len(lt)))
                media = {k: it[k] for k in ("images", "video") if k in it}
                rec = {"id": it["id"], "prompt": it["prompt"], "media": media,
                       "vision_s": round(vision_s, 3), "mtp": mtp_stats, "prompt_tokens": len(ids),
                       "answer": tok.decode(toks),
                       "answer_ids": toks, "new_tokens": len(toks), "ttft_s": round(ttft, 3),
                       "decode_s_per_token": round(dec, 4), "stopped_on_eos": bool(toks) and toks[-1] in eos,
                       "check_steps_vs_prefill": {"max_abs_logit": float(d.max()),
                                                  "max_rel_logit": float((d.max(-1).values /
                                                                          full.abs().max(-1).values).max()),
                                                  "same_argmax": bool((full.argmax(-1) == logits.argmax(-1)).all()),
                                                  "worst_positions": [[int(i), round(float(v), 2)] for v, i in
                                                                      zip(*d.max(-1).values.topk(min(5, len(d))))],
                                                  "argmax_differs_at": torch.nonzero(full.argmax(-1) !=
                                                                                     logits.argmax(-1))[:, 0].tolist()},
                       "vs_reference": {"same_prefix_tokens": same, "reference_tokens": len(lt),
                                        "identical": toks == lt, "reference_answer": refs.get(it["id"], {}).get("answer")}
                       if refs else None}
                fo.write(json.dumps(rec, ensure_ascii=False) + "\n")
                fo.flush()
                print(json.dumps({k: rec[k] for k in ("id", "prompt_tokens", "new_tokens", "ttft_s",
                                                      "decode_s_per_token")}), rec["answer"][:300].replace("\n", " "),
                      rec["check_steps_vs_prefill"], (rec["vs_reference"] or {}).get("same_prefix_tokens"), flush=True)
        elif task == "bench":
            # batch-1 latency: time to first token (prefill + lm_head) by prompt length, decode ms/token by context.
            # Each point twice: the first run of a shape includes compilation, the second is the warm number.
            pts = [int(v) for v in a.bench_lengths.split(",")]
            src = bench_tokens(max(pts) + 64)
            res = {"ttft": [], "decode": []}
            for n, lmax in [(v, a.lmax if v <= a.lmax - 64 else a.long_lmax) for v in pts]:
                for rep in range(2):
                    eng.reset(lmax)
                    t1 = time.perf_counter()
                    nxt = int(eng.next_logits(eng.push(src[:n])).argmax())
                    ttft = time.perf_counter() - t1
                    steps, parts = [], []
                    for _ in range(33):
                        t2 = time.perf_counter()
                        h = eng.push([nxt])
                        t3 = time.perf_counter()
                        nxt = int(eng.next_logits(h).argmax())
                        steps.append(time.perf_counter() - t2)
                        parts.append((eng.last_host_pre_s, sum(eng.last_stage_s), eng.last_host_post_s,
                                      time.perf_counter() - t3))
                    warm = sorted(steps[1:])
                    res["ttft"].append({"prompt": n, "lmax": lmax, "run": rep, "ttft_s": ttft})
                    res["decode"].append({"context": n, "lmax": lmax, "run": rep, "first_step_s": steps[0],
                                          "ms_per_token_median": 1000 * warm[len(warm) // 2],
                                          "ms_per_token_p90": 1000 * warm[int(len(warm) * 0.9)],
                                          "stage_ms_last_step": [round(1000 * v, 2) for v in eng.last_stage_s],
                                          "split_ms_median": dict(zip(
                                              ("host_in", "cores", "mixer", "lm_head"),
                                              [round(1000 * sorted(p[i] for p in parts[1:])[16], 2)
                                               for i in range(4)]))})
                    print(f"bench prompt {n} run {rep}: ttft {ttft:.2f}s, decode median "
                          f"{res['decode'][-1]['ms_per_token_median']:.1f} ms/token "
                          f"{res['decode'][-1]['split_ms_median']}", flush=True)
                    if a.mtp:  # speculative decoding at this context (random tokens: a low acceptance rate)
                        eng.reset(lmax)
                        st_ = []
                        toks, _ = eng.generate(src[:n], 65, on_token=lambda t: st_.append(time.perf_counter()),
                                               mtp=True)
                        res.setdefault("decode_mtp", []).append(
                            {"context": n, "lmax": lmax, "run": rep, "tokens": len(toks), **eng.mtp_stats,
                             "ms_per_token": 1000 * (st_[-1] - st_[0]) / max(len(st_) - 1, 1)})
                        print(f"bench prompt {n} run {rep} mtp: {res['decode_mtp'][-1]}", flush=True)
                    (out / "bench.json").write_text(json.dumps(res, indent=1))
            meta["bench"] = "bench.json"
        elif task == "batch":
            eos = {tok.convert_tokens_to_ids(s) for s in ("<|im_end|>", "<|endoftext|>")}
            items = [json.loads(l) for l in open(a.prompts) if l.strip()][: a.limit or None]
            refs = {j["id"]: j for j in map(json.loads, open(a.reference))} if a.reference else {}
            reqs = []
            for it in items:
                _, ids, rpos, visual, _ = build(it)
                reqs.append({"id": it["id"], "ids": ids, "rpos": rpos, "visual": visual})
            res = {"prompts": a.prompts, "max_new": a.max_new, "lmax": a.lmax, "runs": []}
            for slots in [int(v) for v in a.batch_slots.split(",")]:
                for rep in range(2):  # the first run of a slot count includes compilation
                    got, st = eng.serve(reqs, a.max_new, slots, eos, lmax=a.lmax)
                    by_busy = {}
                    for b_, s_ in zip(st["busy"], st["step_s"]):
                        by_busy.setdefault(b_, []).append(s_)
                    # equal over the shorter of the two (the reference may have a different --max-new)
                    same = []
                    for k in (k for k in got if k in refs):
                        g_, r_ = got[k]["tokens"], refs[k]["answer_ids"]
                        same.append(g_[:len(r_)] == r_[:len(g_)])
                    run_ = {"slots": slots, "run": rep, "requests": len(reqs), "new_tokens": st["new_tokens"],
                            "wall_s": round(st["wall_s"], 2), "prefill_s": round(st["prefill_s"], 2),
                            "tokens_per_s": round(st["new_tokens"] / st["wall_s"], 2),
                            "decode_steps": st["steps"],
                            "step_ms_median_by_busy": {b_: round(1000 * sorted(v)[len(v) // 2], 1)
                                                       for b_, v in sorted(by_busy.items())},
                            "ttft_s_median": round(sorted(v["ttft_s"] for v in got.values())[len(got) // 2], 2),
                            "identical_to_reference": f"{sum(same)}/{len(same)}" if refs else None}
                    res["runs"].append(run_)
                    print("batch", json.dumps(run_), flush=True)
                    if rep == 1:
                        with open(out / f"batch_answers_slots{slots}.jsonl", "w") as fo:
                            for k, v in got.items():
                                fo.write(json.dumps({"id": k, "answer": tok.decode(v["tokens"]),
                                                     "answer_ids": v["tokens"]}, ensure_ascii=False) + "\n")
                    (out / "batch.json").write_text(json.dumps(res, indent=1))
            meta["batch"] = "batch.json"
        elif task == "profile":
            # per-layer device time (synchronised after each layer) for a prefill chunk of each size and one decode step
            src = bench_tokens(2048 + 64)
            prof = {}
            for n in (512, 2048):
                for rep in range(2):
                    eng.reset(a.lmax)
                    eng.push(src[:n])
                    pre = {}
                    for s_ in stages:
                        pre.update(s_.call("layer_ms"))
                    eng.push([src[n]])
                    dec = {}
                    for s_ in stages:
                        dec.update(s_.call("layer_ms"))
                    prof[f"prefill{n}_run{rep}"] = pre
                    prof[f"decode_after{n}_run{rep}"] = dec
                    print(f"profile {n} run {rep}: prefill layers ms {pre}", flush=True)
                    print(f"profile {n} run {rep}: decode layers ms {dec}", flush=True)
            (out / "profile.json").write_text(json.dumps(prof, indent=1))
        (out / "run_meta.json").write_text(json.dumps(meta, indent=1))
    for s in stages:
        try:
            meta.setdefault("device_mem_gib", []).append([round(v / 2**30, 2) for v in s.call("mem")])
        except Exception as e:  # noqa: BLE001
            meta["mem_error"] = str(e)
    (out / "run_meta.json").write_text(json.dumps(meta, indent=1))
    for s in stages:
        s.call("stop")
    print("ALL DONE", json.dumps(meta), flush=True)


if __name__ == "__main__":
    main()
