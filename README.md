# Qwen4-35B-A3B on AWS Neuron (Inferentia2 / Trainium)

[Precompiled NEFF Graphs (Hugging Face)](https://huggingface.co/avelin-ai/qwen4-35b-a3b-neuron-neff) | [Release Note](https://avelin.ai/news/avelin-ai-open-sources-qwen4-35b-a3b-port-for-aws-neuron) | [AI Lab Papers](https://avelin.ai/lab) | [AVELIN AI](https://avelin.ai)

An open-source PyTorch hardware port of [`Qwen/Qwen4-35B-A3B`](https://huggingface.co/Qwen/Qwen4-35B-A3B) (35B Mixture-of-Experts, 3B active parameters) to AWS NeuronCores through `torch-neuronx` (`torch.compile(backend="neuron")`), developed by **[AVELIN AI Lab](https://avelin.ai/lab)**.

At the time of release (December 2026), neither AWS Neuron SDK 2.34 nor `optimum-neuron` 0.4.5 supports Qwen4, Qwen3.5, or hybrid GatedDeltaNet linear attention, making this the first public port of `Qwen4-35B-A3B` to AWS Inferentia2 and Trainium1 silicon. All 40 decoder layers stay resident on the 12 NeuronCore-v2 cores of one `inf2.24xlarge` instance in `bf16` (with the 256-expert router in `fp32`), verified for numerical parity against an `fp32` CPU reference up to 32K context.

> **v0.1 Reference Implementation (Functional Bring-Up).** This release establishes compiler lowering, deterministic 12-core sharding, verified numerical parity ([Results](#results)), and zero-compile startup via precompiled NEFF graphs. Custom NKI kernels for the chunked delta rule, block-grouped MoE, and sparse attention, together with tensor parallelism across cores and batching, are tracked in the [engineering roadmap](#limitations-and-roadmap). Code layout and precompiled graph sets may evolve across versions.

Precompiled graphs for this exact setup are on Hugging Face at [`avelin-ai/qwen4-35b-a3b-neuron-neff`](https://huggingface.co/avelin-ai/qwen4-35b-a3b-neuron-neff) (see [Precompiled graphs](#precompiled-graphs)), cutting one-time full-shape warm-up on `inf2.24xlarge` from ~24 minutes to ~7 minutes. Model weights are not redistributed: download them directly from [`Qwen/Qwen4-35B-A3B`](https://huggingface.co/Qwen/Qwen4-35B-A3B).

## What is in Qwen4-35B-A3B, and what had to change

The model has 35B parameters, about 3B active per token. Its checkpoint is 114 GB in bf16, and 41 GB of that is one
lookup table.

| Part | In the model | In the port |
|---|---|---|
| 30 GatedDeltaNet layers (linear attention) | chunked gated delta rule, `solve_triangular` per chunk | the same algorithm; the unit-lower-triangular solve becomes a static block inverse (16×16 forward substitution, then 2×2 block inversion), because Neuron has no `solve_triangular` lowering |
| 10 full-attention layers with QSA (sparse attention, budget 2 048 tokens) | token selection through `topk` index lists | dense causal attention while every token fits the budget, which is the same computation. Past 2 048 tokens, index lists gathered per block of 64 queries. Ties between zero scores are broken by index (the reference's own `deterministic=True` mode) |
| MoE, 256 experts, top-8, plus a shared expert | loop over the experts that were hit (`nonzero`, data-dependent) | static shapes. Prefill: assignments grouped by expert into blocks of 64 rows, one batched matmul over blocks with gathered weights (MegaBlocks-style). Decode: the 8 chosen experts' weights gathered per token. Router logits in fp32 |
| Per-layer n-gram embeddings (PLE): a 20.5B-parameter table | `nn.Embedding` | the table stays on the host, memory-mapped; the n-gram ids (int64 hashing) are computed on the host; the rows are sent to the device as embeddings |
| Hyper-connections (4 streams) and the final mixer | — | unchanged |

Parameter names match the checkpoint, so the same safetensors load into the port and into `transformers`.

### Layout on the machine

- **Layers:** 40 layers on 12 cores, 4 or 3 per core, one process per core (`NEURON_RT_VISIBLE_CORES`). A request
  goes through the cores in layer order. Each core uses 4.8–6.5 GiB of its 16 GB (5.6–7.8 GiB reserved).
- **Host:** token embeddings, the n-gram table rows and the n-gram hashing.
- **Last core:** the final mixer and `lm_head`, bf16.
- **One compiled graph per chunk shape.** Every layer call is one chunk of T new tokens (T ∈ {1, 512, 1024, 2048},
  right-padded). The layer's state goes in and out as fixed-size tensors, so one graph serves every position:
  - GatedDeltaNet: the conv inputs and an fp32 recurrent state. Padding tokens get g = 0 and β = 0, so the state
    stays exact.
  - Attention: the K/V caches and the QSA indexer keys, written with gather + `where` (no scatter).
  - PLE: its conv input.
- **Prompts and decoding:** prompts longer than 2 048 tokens are fed in 2 048-token chunks; a decode step is a chunk
  with T = 1.

## Results

All results come from one `inf2.24xlarge` (Inferentia2: 12 NeuronCore-v2, the same core as Trainium1), us-east-2,
Neuron DLAMI SDK 2.34 (`torch-neuronx` 2.14.3.1, `neuronx-cc` 2.29.16866), bf16 with the router in fp32, batch 1.
Raw files are in [`results/`](results/).

### Accuracy

- **Generation, 52 prompts** in English, Spanish, Arabic, Chinese and Russian, plus code and arithmetic
  ([`prompts/multilingual.jsonl`](prompts/multilingual.jsonl)), greedy, thinking off, compared with the same port in
  fp32 on CPU ([`scripts/score_answers.py`](scripts/score_answers.py),
  [`multilingual_score.json`](results/multilingual_score.json)):

  | | bf16 on inf2 | fp32 on CPU |
  |---|---|---|
  | Answer contains the expected fact / result | 52 of 52 | 52 of 52 |
  | Stops on EOS within 256 tokens | 51 of 52 | 51 of 52 |
  | Switches language mid-answer | 3 of 52 | 1 of 52 |
  | Token-for-token identical to fp32 | 28 of 52 | — |

  The other 24 answers part from the fp32 ones at a near-tie (median at token 15) and stay on topic. The three
  language switches: `ar_def` drops into English mid-sentence in fp32 too, and so does `transformers` itself in bf16
  on CPU, so it is the model's; `ar_email` (an English word glued to an Arabic suffix) and `ru_trainium` (a Chinese
  word inside a Russian one) are bf16-only. On `ru_trainium`, `transformers` in bf16 also slips, with an English word
  instead ([`scripts/transformers_gen.py`](scripts/transformers_gen.py),
  [`gen_multilingual_transformers_bf16_cpu.jsonl`](results/gen_multilingual_transformers_bf16_cpu.jsonl)). The 5
  short demo prompts ([`gen_answers_inf2.jsonl`](results/gen_answers_inf2.jsonl)) are all correct; 4 of 5 are
  token-identical to fp32.
- **Classification readout:** 120 multiple-choice prompts (239–2 517 tokens; an internal set, not published),
  compared by the softmax over the option-letter logits, against `transformers` in fp32 on CPU. For scale, the same
  comparison for `transformers` itself in bf16 on CPU:

  | Against `transformers` fp32 on CPU | argmax changes | \|Δp\| p50 | p95 | max |
  |---|---|---|---|---|
  | this port, bf16 on inf2 (router in fp32) | 2 of 120 | 0.004 | 0.19 | 0.66 |
  | `transformers` bf16 on CPU | 5 of 120 | 0.005 | 0.26 | 0.77 |
  | `transformers` bf16 on CPU, router in fp32 | 4 of 120 | 0.002 | 0.19 | 0.42 |

  The port's deviation in bf16 is of the same size as the reference implementation's own bf16 deviation.

  With 256 experts and top-8, bf16 noise in the router logits flips expert choices. Computing the router logits in
  fp32 halves the worst cases, and this is the main reason the port keeps them in fp32.
- **31 022-token prompt, with QSA active:** the same decision as the port in fp32 on CPU; max |Δp| 0.0006.

### Baseline profile (v0.1 pre-NKI lowering, batch 1)

Warm numbers (the second run of each shape), measured with the code in this repository
([`bench_inf2.24xlarge.json`](results/bench_inf2.24xlarge.json)).

| Prompt, tokens | Time to first token | Decode, ms/token | Tokens/s |
|---|---|---|---|
| 128 | 1.35 s | 76.9 | 13.0 |
| 512 | 1.31 s | 76.9 | 13.0 |
| 2 048 | 5.20 s | 86.0 | 11.6 |
| 4 000 | 13.3 s | 86.3 | 11.6 |
| 8 192 | 48.0 s | 128.0 | 7.8 |
| 30 958 | 186.4 s | 131.1 | 7.6 |

Decode cost follows the static shapes, not the exact length. Past 2 048 tokens of context, attention switches from
dense to QSA gathering (+9 ms per token). Prompts longer than 4 032 tokens use a 32 768-token cache instead of a
4 096-token one, and the QSA indexer scores the whole cache (+42 ms), so 8 192 and 30 958 tokens decode at the same
speed.

**Where the decode time goes** (76.9 ms per token at short context): the 12 cores take 69.2 ms in total, 1.3–2.1 ms
per layer; `lm_head` on the last core takes 6.8 ms; the host takes 0.9 ms. After a 2 048-token prompt the layers take
1.4–4.5 ms.

**Where the prefill time goes,** per layer for a 2 048-token chunk
([`profile_layers_inf2.json`](results/profile_layers_inf2.json)):

| Layer | Time | Breakdown |
|---|---|---|
| Attention | 56 ms | — |
| GatedDeltaNet | 137–146 ms | MoE ≈ 47 ms; the chunked delta rule ≈ 90 ms (32 sequential chunks of 64 tokens, each with many small ops) |

For a 512-token chunk: attention 25–26 ms, GatedDeltaNet 31–34 ms.

**Why v0.1 is un-fused:** This baseline compiles standard PyTorch operations through `torch-neuronx` without custom NKI kernels, tensor parallelism across cores (decode steps sequentially through the 12 pipeline cores), or FP8/FP4 quantization and MTP speculation. As the per-layer profile above shows, replacing the 32 sequential HLO chunks of the delta rule and the block-grouped MoE with fused NKI kernels and tensor-parallel sharding is the main throughput target in [Limitations and roadmap](#limitations-and-roadmap).

**Optimizations made so far,** each checked for accuracy on device:

| Change | Effect |
|---|---|
| Dense attention while the context fits the QSA budget | 512-token prefill 2.5 → 1.6 s; 2 048: 10.9 → 7.9 s |
| `lm_head` moved from host fp32 to the last core | decode 170 → 78.5 ms/token |
| The host no longer runs the final mixer when the last core computes the logits | decode 78.5 → 76.9 ms/token |
| Block-grouped MoE dispatch instead of a capacity buffer sized by the busiest expert | 2 048-token prefill 7.8 → 5.2 s |

## Quick start

1. Start an `inf2.24xlarge` or a `trn1.32xlarge` from the **Deep Learning AMI Neuron (Ubuntu 24.04), SDK 2.34**. The
   machine needs 12 NeuronCores with 16 GB each and about 120 GB of free local disk for the weights.
2. Install the dependencies, download and verify the weights:

   ```bash
   git clone https://github.com/avelin-ai/qwen4-neuron && cd qwen4-neuron
   bash scripts/setup_dlami.sh             # ~15 min for the weights; checks SHA-256 of all 35 files
   ```

3. Optionally, copy the precompiled graphs into the compile cache to skip tens of minutes of compilation (see
   [Precompiled graphs](#precompiled-graphs)).
4. Run:

   ```bash
   export PATH=$(cat logs/venv_path)/bin:$PATH  # neuronx-cc must be on PATH in the worker processes
   python src/run.py --model-dir weights/Qwen4-35B-A3B --cores 12 --tasks gen,bench --out-dir results/run
   ```

   - `gen` answers [`prompts/demo.jsonl`](prompts/demo.jsonl) and checks one prefill over prompt + answer against the
     one-token steps.
   - `bench` measures time to first token and decode by length.
   - `profile` gives per-layer device times. Run it on its own (`--tasks profile`): it syncs after every layer.

   Compilation from scratch takes 1–12 minutes per new shape, 135 graphs in all (about 25 minutes for the
   full run); with the [precompiled graphs](#precompiled-graphs) nothing is compiled.

**Without Neuron:** [`src/chat_cpu.py`](src/chat_cpu.py) runs the same port on CPU in fp32 with 32 GB of RAM. Only the
dense part, about 11 GB, is loaded. The chosen experts and the n-gram rows are read from the memory-mapped
checkpoint. It runs at a few seconds per token, which is useful as a reference.

## Tests

The tests run on CPU, need no Neuron, and use a tiny random Qwen4 config:

```bash
python tests/test_parity_tiny.py   --out results/tests/parity_tiny.json      # port vs transformers: causal, QSA, padding, MoE, bf16, backward
python tests/test_generate_tiny.py --out results/tests/generate_tiny.json    # prefill vs steps vs transformers' cache
python tests/test_qsa_gather.py    --out results/tests/qsa_gather_tiny.json  # QSA index lists vs the dense mask, up to 6 000 tokens
python tests/test_device_tiny.py   --out results/tests/device_tiny.json      # chunked fixed-state engine vs one prefill
```

[`tests/test_moe_blocks_device.py`](tests/test_moe_blocks_device.py) needs one NeuronCore. It checks the MoE block
dispatch on device against the CPU at full Qwen4 sizes.

The tests need `transformers` at commit `7244d1e8` (5.28.0.dev0, the first with `qwen4_moe`).

## Pitfalls we hit

1. **Random-weight tests miss numerical instability.** The first `solve_triangular` replacement, the product
   (I+N)(I+N²)…(I+N³²), is exact in exact arithmetic and passed on random keys (3e-7). With real, highly correlated
   keys it produced NaN. A block inverse fixed it.
2. **Router precision decides whether bf16 is usable.** In bf16, the router logits of 256 experts are quantised more
   coarsely than the gaps between them, so 19–27% of tokens get a different top-8 in every layer. With fp32 router
   logits, 0.5–1.5% do. Even CPU fp32 against CPU fp32 is not bitwise stable for this MoE over 40 layers: gaps
   between the 8th and 9th expert go down to 4e-9.
3. **QSA ties.** After the ReLU, many group scores are exactly 0. When the budget cuts through a run of ties, the
   selection depends on how `topk` orders equal values, which differs between CPU and NeuronCore and even with row
   length on CPU. `transformers` has a deterministic mode (`select_topk_indices(..., deterministic=True)`) but does
   not call it. The port breaks ties by index, which matches that mode.
4. **Eager ops with indices fail on device.** Un-compiled (eager) gather, `index_add` or `cat` on int64 index tensors
   raised `NRT status 1006: indirect memcopies ... out of bound` on NeuronCore-v2. Compile everything, and keep host
   glue off the device.
5. **Capacity-style MoE dispatch does not fit.** A [256, tokens, 2048] buffer is 32 times the routed work.
   Bucket padding makes it worse: identical pad tokens all route to the same 8 experts. It hit the 16 GB core limit
   and a compiler address overflow (`NCC_IBIR243`). Block-grouped dispatch has a static size of N·K + E·(block − 1)
   rows.
6. **A wrong gradient through repeated heads (Neuron backward):** when key heads are repeated to match value heads
   with `repeat_interleave`, `expand + reshape` or a 0/1 matmul, gradients compiled with
   `torch.compile(backend="neuron")` disagree with CPU eager; the forward pass is exact. Repeating with
   `unbind + stack` gives matching gradients, so the port uses it. Measured on `trn1.2xlarge`, each configuration in a
   fresh process with the compile caches wiped ([`repro_gdn_grad_trn1.jsonl`](results/repro_gdn_grad_trn1.jsonl)):

   | Function | Repeat | Relative error of the q / k gradients |
   |---|---|---|
   | the port's delta rule, 2 → 4 heads, 5 seeds | `repeat_interleave`, `expand + reshape` | 0.65–1.0 / 11–28 |
   | same | 0/1 matmul | 0.65–1.0 / 640–5 800 |
   | same | `unbind + stack`, or no repeat | ≤ 4e-6 / ≤ 3e-6 |
   | the delta rule at model size, 16 → 32 heads, d = 128, 3 seeds | `repeat_interleave` | 3.2e4–4.2e4 / 0.65–0.84 |
   | same | `unbind + stack` | ≤ 3e-6 / ≤ 2e-6 |
   | a 4-line function, no code from this port ([`repro_repeat_grad_minimal.py`](tests/repro_repeat_grad_minimal.py)), 3 seeds | `repeat_interleave` | ~3e-7 / 0.74–8.8e4 |
   | same | `unbind + stack` | ~3e-7 / ≤ 4e-7 |

   The same functions are exact on CPU under eager, `aot_eager` and Inductor and pass float64 `gradcheck`, and
   `repeat_interleave` alone is exact on device. Taking the gradient of q alone (`torch.autograd.grad`) is just as
   wrong, so it is not only a multi-output effect. It may be related to
   [torch-neuronx#1039](https://github.com/aws-neuron/torch-neuronx/issues/1039). This only matters for training.
7. **Environment:**
   - `neuronx-cc` must be on `PATH` inside spawned workers, otherwise you get `posix_spawn failed`.
   - `torch-neuronx` needs `libnrt` at import time, so you cannot compile on a laptop.
   - `neuronx-cc` under x86 emulation on Apple Silicon dies with SIGILL.
8. **The host `lm_head` was the decode bottleneck:** [248k × 2048] in fp32 took 75–80 ms per token. On a core in bf16
   it takes 6.7 ms.
9. **The compile cache is keyed by source line numbers:** the HLO carries `source_file` / `source_line` metadata for
   every op (file names only, no paths), and the cache key covers it. Editing a comment that shifts lines in a model
   file makes every graph with ops from the shifted lines miss the cache. We saw it happen: after edits to comments,
   every graph the first prompt needed (15) was compiled again, each the same size as a cached graph, and in the pair
   we unpacked only the debug info differed. Precompiled graphs therefore match one exact version of the code.

## Precompiled graphs

Hugging Face repository:
[`avelin-ai/qwen4-35b-a3b-neuron-neff`](https://huggingface.co/avelin-ai/qwen4-35b-a3b-neuron-neff). It holds 135
NEFF files, 92 MB in total, with no model weights inside: the weights are graph inputs, and the embedded constants
total 2.4 MB (identity matrices and masks).

The graphs are reusable only with all of the following unchanged:

- Neuron SDK 2.34 (`neuronx-cc` 2.29.16866, `torch-neuronx` 2.14.3.1);
- `inf2.24xlarge` (`trn1` has the same NeuronCore-v2, but we have not tested reuse there);
- this exact code: `src/qwen4_neuron.py`, `src/qwen4_device.py` and `src/qwen4_generate.py` byte for byte, because
  the cache key includes source line numbers (pitfall 9); 12 cores and the layer split 4,4,4,4,3,…;
- chunk sizes {1, 512, 1024, 2048}, Lmax 4 096 or 32 768, bf16.

Copy them into the compile cache before the first run:

```bash
hf download avelin-ai/qwen4-35b-a3b-neuron-neff --local-dir neff
(cd neff && sha256sum -c SHA256SUMS) && mkdir -p /tmp/neff_cache && cp -r neff/neff_cache/. /tmp/neff_cache/
```

**Verified:** on `inf2.24xlarge`, with these graphs copied into an empty cache, the whole `--tasks gen,bench` run
(prompts up to 30 958 tokens) compiled nothing new. The one-time warm-up (first run of every shape minus the second)
took about 7 minutes instead of about 24 with an empty cache.

## Limitations and roadmap

- **Speed** (see the profile above):
  - NKI kernels for the chunked delta rule (a community kernel for Qwen3.5's GatedDeltaNet exists), for the
    block-grouped MoE, and for QSA over long contexts;
  - tensor parallelism across cores, since decode now runs the 40 layers one after another;
  - batching and a serving front end.
- **Hardware:** only `inf2.24xlarge` has been measured. `trn1.32xlarge` has the same core and should behave the same;
  Trainium2 is untested.
- **Scope:** only the text model. The vision tower and the MTP head are not ported.
- **Training:** one training step on a tiny config was checked on a trn1 core during development (all gradients
  within 1e-5 of the CPU, with the head-repeat workaround from pitfall 6). That device check is not among the tests in
  this repository, which check the backward pass on CPU only. No real fine-tuning run has been done on Neuron yet.

## About AVELIN AI Lab

Developed by **[AVELIN AI Lab](https://avelin.ai/lab)**, the systems and precision research group at **[AVELIN AI](https://avelin.ai)**.

AVELIN AI builds proprietary compact [Decision AI](https://avelin.ai/decision-ai) models and a pure-Rust runtime where our AI picks the best model for each enterprise workload on the client's own servers or in any cloud. Separate from AVELIN's proprietary Decision AI models, our lab open-sources hardware ports of newly released architectures (such as `Qwen4-35B-A3B`) to stress-test non-CUDA compilers, reduced-precision decision parity, and multi-chip execution across GPUs, Google Cloud TPUs, and AWS Trainium and Inferentia.

Related empirical studies on AWS Trainium1 and reduced-precision inference at [avelin.ai/lab](https://avelin.ai/lab):

- [GPU fp16 vs Compiled Trainium1 bf16 on One Decoder Model: 40 of 40 Decisions Agree, Largest Probability Shift 0.0085](https://avelin.ai/lab/same-decision-on-two-serving-paths-fp16-gpu-and-compiled-accelerator-graph)
- [Compiled Bucket Grids on Trainium1, One Decoder Model: Bucket Fill Moves Prefill Latency by at Most 0.021%](https://avelin.ai/lab/decision-latency-pays-the-compiled-bucket-not-the-request-length)
- [Reduced-Precision Decision Stability Against FP32](https://avelin.ai/lab/reduced-precision-decision-stability-roberta-mnli)

## License

The code is Apache-2.0 ([LICENSE](LICENSE)). It is a re-implementation following the `transformers` Qwen4
(`qwen4_moe`) modeling code, Copyright 2026 The Qwen Team and The HuggingFace Inc. team, Apache-2.0. Model weights:
see the [Qwen4-35B-A3B license](https://huggingface.co/Qwen/Qwen4-35B-A3B).
