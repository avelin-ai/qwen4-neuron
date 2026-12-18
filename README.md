# Qwen4-35B-A3B on AWS Neuron (Inferentia2 / Trainium)

[Precompiled NEFF Graphs (Hugging Face)](https://huggingface.co/avelin-ai/qwen4-35b-a3b-neuron-neff) | [Release Note](https://avelin.ai/news/avelin-ai-open-sources-qwen4-35b-a3b-port-for-aws-neuron) | [AI Lab Papers](https://avelin.ai/lab) | [AVELIN AI](https://avelin.ai)

An open-source PyTorch hardware port of [`Qwen/Qwen4-35B-A3B`](https://huggingface.co/Qwen/Qwen4-35B-A3B) (35B Mixture-of-Experts, 3B active parameters) to AWS NeuronCores through `torch-neuronx` (`torch.compile(backend="neuron")`), developed by **[AVELIN AI Lab](https://avelin.ai/lab)**: the text model, the vision encoder (images and video, with multimodal rotary positions), the multi-token-prediction (MTP) head for speculative decoding, and simple batching of several requests.

At the time of release (December 2026), neither AWS Neuron SDK 2.34 nor `optimum-neuron` 0.4.5 supports Qwen4, Qwen3.5, or hybrid GatedDeltaNet linear attention, making this the first public port of `Qwen4-35B-A3B` to AWS Inferentia2 and Trainium1 silicon. All 40 decoder layers, the vision encoder and the MTP head stay resident on the 12 NeuronCore-v2 cores of one `inf2.24xlarge` instance in `bf16` (with the 256-expert router in `fp32`), verified for numerical parity against an `fp32` CPU reference up to 32K context.

> **v0.2: images, video, MTP and batching.** v0.1 ([tag `v0.1`](https://github.com/avelin-ai/qwen4-neuron/tree/v0.1)) was the text model. v0.2 adds the vision encoder for images and video, MTP speculative decoding (82.3 → 66.9 ms per token at short context), batching of 4 or 8 requests (11.9 → 23.1 tokens/s of generation), and a fix for prompts with an odd length above 256 tokens ([pitfall 10](#pitfalls-we-hit)). Custom NKI kernels for the chunked delta rule, block-grouped MoE, and sparse attention, together with tensor parallelism across cores, are tracked in the [engineering roadmap](#limitations-and-roadmap). Code layout and precompiled graph sets may evolve across versions.

Precompiled graphs for this exact setup are on Hugging Face at [`avelin-ai/qwen4-35b-a3b-neuron-neff`](https://huggingface.co/avelin-ai/qwen4-35b-a3b-neuron-neff) (see [Precompiled graphs](#precompiled-graphs)): 212 graphs for text, images, MTP and batching, so the first run compiles nothing. Model weights are not redistributed: download them directly from [`Qwen/Qwen4-35B-A3B`](https://huggingface.co/Qwen/Qwen4-35B-A3B).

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
| Vision encoder: 27-block ViT, 16×16 patches, 2 frames per temporal patch, 2×2 merge | variable number of patches; position embeddings interpolated per image | the same layers; patches padded to a few static sizes (256, 1 024, 2 048, 4 096) with the padding masked; attention per frame pair in blocks of 1 024 queries. Images and video frames go through the Qwen processors from `transformers` |
| Multimodal rotary positions (M-RoPE): time, height and width, interleaved over the rotary channels | positions computed per request | the same positions, computed on the host and passed to every layer as a [3, batch, tokens] tensor. Text after an image continues from the image's largest position, so an image of 300 patches takes about 20 positions |
| MTP head: one extra full-attention + MoE layer that guesses the token after next | used by GPU runtimes for speculative decoding | ported with its own state; greedy speculation with one guess, checked by the main model in a chunk of 2 tokens; on a miss, the delta-rule and convolution states roll back to the state after the first token |

Parameter names match the checkpoint, so the same safetensors load into the port and into `transformers`.

### Layout on the machine

- **Layers:** 40 layers on 12 cores, 4 or 3 per core, one process per core (`NEURON_RT_VISIBLE_CORES`). A request
  goes through the cores in layer order. Each core uses 4.8–7.5 GiB of its 16 GB (5.6–8.8 GiB reserved; the
  most on the last core, with `lm_head` and the MTP head).
- **Host:** token embeddings, the n-gram table rows and the n-gram hashing.
- **Last core:** the final mixer, `lm_head` and the MTP head, bf16.
- **Vision encoder:** on core 10, next to its 3 decoder layers; one graph per patch size.
- **One compiled graph per chunk shape.** Every layer call is one chunk of T new tokens (T ∈ {1, 2, 512, 1024,
  2048}, right-padded; T = 2 is the speculative check). The layer's state goes in and out as fixed-size tensors, so one graph serves every position:
  - GatedDeltaNet: the conv inputs and an fp32 recurrent state. Padding tokens get g = 0 and β = 0, so the state
    stays exact.
  - Attention: the K/V caches and the QSA indexer keys, written with gather + `where` (no scatter).
  - PLE: its conv input.
- **Prompts and decoding:** prompts longer than 2 048 tokens are fed in 2 048-token chunks; a decode step is a chunk
  with T = 1.
- **Batching:** each new request is read on its own with the same graphs, then its state is copied into a free slot
  of a batched state (4 or 8 slots). One decode step then runs every busy slot together, each at its own position; a
  slot that finishes takes the next request at once. MTP is used for single requests only.

## Results

All results come from one `inf2.24xlarge` (Inferentia2: 12 NeuronCore-v2, the same core as Trainium1), us-east-2,
Neuron DLAMI SDK 2.34 (`torch-neuronx` 2.14.3.1, `neuronx-cc` 2.29.16866), bf16 with the router in fp32.
Raw files are in [`results/`](results/).

### Accuracy

- **Generation, 52 prompts** in English, Spanish, Arabic, Chinese and Russian, plus code and arithmetic
  ([`prompts/multilingual.jsonl`](prompts/multilingual.jsonl)), greedy, thinking off, compared with the same port in
  fp32 on CPU ([`scripts/score_answers.py`](scripts/score_answers.py)):

  | | bf16 on inf2, one request | bf16 on inf2, MTP speculation | fp32 on CPU |
  |---|---|---|---|
  | Answer contains the expected fact / result | 52 of 52 | 51 of 52 | 52 of 52 |
  | Switches language mid-answer | 1 of 52 | 1 of 52 | 1 of 52 |
  | Characters of a script the language does not use | 0 | 0 | 0 |
  | Token-for-token identical to fp32 | 28 of 52 | 27 of 52 | — |

  Files: [one request](results/batch_multilingual_slots1.jsonl) (up to 128 new tokens,
  [score](results/batch_multilingual_slots1_score.json)), [MTP](results/gen_multilingual_inf2_mtp.jsonl) (up to 256,
  [score](results/gen_multilingual_inf2_mtp_score.json)), [fp32](results/gen_multilingual_cpu_fp32.jsonl). Three
  one-request answers hit the 128 cap (`ar_planet`, `code_sql`, `code_bug`); all three part from fp32 before token 45,
  so the identical counts do not depend on the cap. The other
  answers part from the fp32 ones at a near-tie (median at token 15) and stay on topic. The language switch is the
  same in all three (`ar_def` drops into English mid-sentence), and `transformers` itself does it in bf16 on CPU
  ([`gen_multilingual_transformers_bf16_cpu.jsonl`](results/gen_multilingual_transformers_bf16_cpu.jsonl)), so it is
  the model's. The one MTP miss, `ar_translate`, repeats the Arabic sentence and stops instead of translating it: the
  end-of-answer token and a line break are nearly tied there, and the 2-token check chunk rounds the other way than
  the 1-token step. The 5 demo prompts with MTP ([`gen_answers_inf2.jsonl`](results/gen_answers_inf2.jsonl)) are
  all correct.
- **Images and video, 8 prompts** ([`prompts/multimodal.jsonl`](prompts/multimodal.jsonl), test pictures in
  [`prompts/media/`](prompts/media/)): three coloured shapes, a sign with text, a bar chart, two images at once,
  8 frames of a moving ball at 2 fps, a Spanish question, a 2 000×1 500 chart (resized to at most 1 M pixels) and a
  256×256 picture. All 8 answers on inf2 are correct, with and without MTP: the shapes and their colours, the sign's
  text, the tallest bar and all four values, the direction of motion
  ([`gen_multimodal_inf2.jsonl`](results/gen_multimodal_inf2.jsonl),
  [`gen_multimodal_inf2_mtp.jsonl`](results/gen_multimodal_inf2_mtp.jsonl); the fp32 CPU answers:
  [`gen_multimodal_cpu_fp32.jsonl`](results/gen_multimodal_cpu_fp32.jsonl)). The vision encoder alone, against the
  `transformers` encoder in fp32 on the same patches ([`scripts/check_vision_real.py`](scripts/check_vision_real.py),
  [`vision_check_real_cpu.json`](results/vision_check_real_cpu.json)), cosine of the output features:

  | Image | port, fp32: min | port, bf16: min / mean | `transformers`, bf16: min / mean |
  |---|---|---|---|
  | 640×480 | 0.9999998 | 0.860 / 0.9972 | 0.879 / 0.9978 |
  | 256×192 | 0.9999998 | 0.996 / 0.9996 | 0.997 / 0.9997 |
  | 2 000×1 500 | 0.9999997 | 0.922 / 0.9977 | 0.783 / 0.9976 |
  | video, 8 frames | 0.9999997 | 0.841 / 0.9977 | 0.815 / 0.9977 |

  In bf16 the port is as close to fp32 as `transformers` itself is.
- **MTP head:** run over 12 answers of the fp32 CPU port, it guesses the next-but-one token right 75% of the time
  (936 guesses, [`mtp_acceptance_cpu_fp32.json`](results/mtp_acceptance_cpu_fp32.json)). On inf2 the guesses were
  accepted 78% of the time over the 52 prompts (1 039 of 1 327) and 90% over the 8 image prompts (199 of 222). Speculation does not change what
  greedy decoding would produce, up to bf16 rounding (see `ar_translate` above).
- **Steps against one pass:** for every answer, `run.py` feeds prompt + answer again in one pass and compares those
  logits with the ones the token-by-token steps produced (`check_steps_vs_prefill` in each answers file). The largest
  difference per answer has a median of 2.7 for text and stays under 8.3 for images, on logits that reach 30–40.
- **Classification readout:** 120 multiple-choice prompts (239–2 517 tokens; an internal set, not published),
  compared by the softmax over the option-letter logits, against `transformers` in fp32 on CPU. Measured with the
  text-only first version of the port, whose text path is the same computation; a readout uses only the one prefill
  pass, so pitfall 10 does not touch it. For scale, the same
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

### Baseline profile (v0.2 pre-NKI lowering, one request)

Warm numbers (the second run of each shape), measured with the code in this repository
([`bench_inf2.24xlarge.json`](results/bench_inf2.24xlarge.json)). MTP: 65 tokens generated with speculation after the
same prompt.

| Prompt, tokens | Time to first token | Decode, ms/token | Tokens/s | With MTP, ms/token | Tokens/s |
|---|---|---|---|---|---|
| 128 | 1.35 s | 82.3 | 12.2 | 66.9 | 14.9 |
| 512 | 1.32 s | 82.3 | 12.2 | 66.9 | 14.9 |
| 2 048 | 5.21 s | 91.7 | 10.9 | 72.7 | 13.8 |
| 4 000 | 13.5 s | 93.7 | 10.7 | 75.7 | 13.2 |
| 8 192 | 43.5 s | 139.2 | 7.2 | 124.1 | 8.1 |
| 30 958 | 186.9 s | 142.9 | 7.0 | 119.2 | 8.4 |

Decode cost follows the static shapes, not the exact length. Past 2 048 tokens of context, attention switches from
dense to QSA gathering (+9 ms per token). Prompts longer than 4 032 tokens use a 32 768-token cache instead of a
4 096-token one, and every step rewrites and scores the whole cache, so 8 192 and 30 958 tokens decode at the same
speed. The MTP rows are a good case: 189 of 196 guesses were accepted there. Over the 52 chat prompts, MTP decoded
at a median of 75.8 ms per token on the 27 answers of 20 tokens or more, and 83.7 ms over all 52, where short answers
are dominated by their first steps.

The text-only first version of this port decoded at 76.9 ms per token. All of the 5.4 ms difference is on the cores (69.2 →
74.5 ms); `lm_head` and the host did not change. The layer graphs of the full port take the 3-D positions and a
position per batch slot; we have not yet found which part of that costs the time. Getting it back is on the
[roadmap](#limitations-and-roadmap).

**Where the decode time goes** (82.3 ms per token at short context): the 12 cores take 74.5 ms in total, 5.5–7.9 ms
each; `lm_head` on the last core takes 6.8 ms; the host takes 0.9 ms.

**Where the prefill time goes,** per layer for a 2 048-token chunk
([`profile_layers_inf2.json`](results/profile_layers_inf2.json), measured with the text-only first version):

| Layer | Time | Breakdown |
|---|---|---|
| Attention | 56 ms | — |
| GatedDeltaNet | 137–146 ms | MoE ≈ 47 ms; the chunked delta rule ≈ 90 ms (32 sequential chunks of 64 tokens, each with many small ops) |

For a 512-token chunk: attention 25–26 ms, GatedDeltaNet 31–34 ms.

### Images and video

The vision encoder runs on its core in 0.16 s for a 640×480 image (300 merged patches) once its graph is loaded. The
first use of each patch size in a process loads that graph, 5–11 s. A 341-token prompt with one 640×480 image then
takes 1.5 s to the first token, the same as text of that length; with a 2 000×1 500 image (972 patches, 1 005-token
prompt), 14 s, most of it the encoder. Decoding after an image is as fast as after text: 83 ms per token, about 70 with
MTP ([`gen_multimodal_inf2.jsonl`](results/gen_multimodal_inf2.jsonl)).

These saved runs start in a fresh process, so the first prompt of each decoder chunk size (`img_shapes` for 512
tokens, `img_two` for 1 024) also pays the one-time load of the 40-layer decoder graphs onto the 12 cores: 79–89 s to
the first token. The first answer of a run also loads the decode-step graphs, so its decode averages 0.71 s per token
(0.89 s with MTP; with MTP, `img_two` also loads a check graph, 0.27 s). Warm prompts of the same size (`img_sign`,
`img_chart`, `img_es`) take 1.52–1.55 s.

### Batching

The 52 prompts, up to 128 new tokens each, through 1, 4 or 8 slots ([`batch_inf2.json`](results/batch_inf2.json); the
second of two runs):

| Slots | One decode step | Generation, tokens/s | Whole run incl. reading prompts, tokens/s | Median time to first token | Identical to one request |
|---|---|---|---|---|---|
| 1 | 83.5 ms | 11.9 | 8.6 | 110 s | — |
| 4 | 180 ms | 21.2 | 12.6 | 69 s | 35 of 52 |
| 8 | 291 ms | 23.1 | 13.1 | 58 s | 34 of 52 |

"Generation" counts the decoded tokens over the time not spent reading prompts. The first token of each answer comes
out of reading its prompt and is not counted; counting it, as `results/summary.json` does, gives 12.2, 21.7 and 23.6.
With all 8 slots busy a step gives 27.5 tokens/s; near the end of a run fewer slots are busy, hence 23.1 over the
whole run.
A step costs the same whatever the number of busy slots. It grows with the number of slots because each request picks
its own 8 experts in every MoE layer, so a step of 8 requests reads up to 64 experts' weights instead of 8. The prompts
are still read one at a time between steps (73 of the 164 s at 8 slots), which is why the whole-run rate grows less
than the generation rate; the time to first token here includes waiting in the queue. Answers in a batch are as
correct as single ones (52 of 52 contain the expected fact at 1, 4 and 8 slots; no foreign characters); those that are
not token-identical part at a near-tie, since a batched matmul rounds differently in bf16. Images in a batch: 8 image
prompts through 4 slots, all correct ([`batch_multimodal_slots4.jsonl`](results/batch_multimodal_slots4.jsonl)).

### What has been optimized

**Why v0.2 is un-fused:** This baseline compiles standard PyTorch operations through `torch-neuronx` without custom NKI kernels, tensor parallelism across cores (decode steps sequentially through the 12 pipeline cores), or FP8/FP4 quantization. As the per-layer profile above shows, replacing the 32 sequential HLO chunks of the delta rule and the block-grouped MoE with fused NKI kernels and tensor-parallel sharding is the main throughput target in [Limitations and roadmap](#limitations-and-roadmap).

**Optimizations made so far,** each checked for accuracy on device:

| Change | Effect |
|---|---|
| Dense attention while the context fits the QSA budget | 512-token prefill 2.5 → 1.6 s; 2 048: 10.9 → 7.9 s |
| `lm_head` moved from host fp32 to the last core | decode 170 → 78.5 ms/token |
| The host no longer runs the final mixer when the last core computes the logits | decode 78.5 → 76.9 ms/token |
| Block-grouped MoE dispatch instead of a capacity buffer sized by the busiest expert | 2 048-token prefill 7.8 → 5.2 s |
| MTP speculation (one guess, checked in a 2-token chunk) | decode 82.3 → 66.9 ms/token at short context |
| Batching, 8 slots | generation 11.9 → 23.1 tokens/s in total (27.5 with all slots busy) |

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
   python src/run.py --model-dir weights/Qwen4-35B-A3B --cores 12 --mtp --tasks gen,bench --out-dir results/run
   python src/run.py --model-dir weights/Qwen4-35B-A3B --cores 12 --mtp --tasks gen \
       --prompts prompts/multimodal.jsonl --max-new 128 --out-dir results/run_mm
   python src/run.py --model-dir weights/Qwen4-35B-A3B --cores 12 --tasks batch \
       --prompts prompts/multilingual.jsonl --max-new 128 --batch-slots 1,4,8 --out-dir results/run_batch
   ```

   - `gen` answers the prompts (text, or text with `images` / `video` fields, as in
     [`prompts/multimodal.jsonl`](prompts/multimodal.jsonl)) and checks one prefill over prompt + answer against the
     one-token steps; `--mtp` decodes with speculation.
   - `bench` measures time to first token and decode by length, with and without MTP.
   - `batch` runs all prompts through 1, 4 or 8 slots.
   - `profile` gives per-layer device times. Run it on its own (`--tasks profile`): it syncs after every layer.
   - `--no-vision` skips loading the vision encoder for text-only use.

   Compilation from scratch takes 1–12 minutes per new shape, 212 graphs for the three commands above (about an hour
   and a half in all); with the [precompiled graphs](#precompiled-graphs) nothing is compiled.

**Without Neuron:** [`src/chat_cpu.py`](src/chat_cpu.py) runs the same port on CPU in fp32 with 32 GB of RAM. Only the
dense part, about 11 GB, is loaded. The chosen experts and the n-gram rows are read from the memory-mapped
checkpoint. It runs at a few seconds per token, which is useful as a reference.

## Tests

The tests run on CPU, need no Neuron, and use a tiny random Qwen4 config:

```bash
python tests/test_parity_tiny.py   --out results/tests/parity_tiny.json      # port vs transformers: causal, QSA, padding, MoE, bf16, backward
python tests/test_generate_tiny.py --out results/tests/generate_tiny.json    # prefill vs steps vs transformers' cache
python tests/test_qsa_gather.py    --out results/tests/qsa_gather_tiny.json  # QSA index lists vs the dense mask, up to 6 000 tokens
python tests/test_device_tiny.py   --out results/tests/device_tiny.json      # chunked fixed-state engine vs one prefill, fp32 and bf16
python tests/test_vision_tiny.py   --out results/tests/vision_tiny.json      # vision encoder, M-RoPE positions, image + video forward vs transformers
python tests/test_mtp_tiny.py      --out results/tests/mtp_tiny.json         # MTP head chunked vs one shot, rollback, speculation = greedy
python tests/test_batch_tiny.py    --out results/tests/batch_tiny.json       # batched serving vs one request at a time, text and images
```

The reports of our runs are in [`results/tests/`](results/tests/). [`scripts/check_vision_real.py`](scripts/check_vision_real.py)
compares the vision encoder with `transformers` on the real weights (CPU, about 10 minutes).

[`tests/test_moe_blocks_device.py`](tests/test_moe_blocks_device.py) needs one NeuronCore. It checks the MoE block
dispatch on device against the CPU at full Qwen4 sizes.

The tests need `transformers` at commit `7244d1e8` (5.28.0.dev0, the first with `qwen4_moe`).

## Pitfalls we hit

1. **Random-weight tests miss numerical instability.** The first `solve_triangular` replacement, the product
   (I + N)⁻¹ = (I − N)(I + N²)…(I + N³²) for the strictly lower triangular 64×64 N, is exact in exact arithmetic and passed on random keys (3e-7). With real, highly correlated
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
10. **bf16 cannot count past 256.** Each chunk is padded to a static length, and the number of real rows was the sum
    of the 0/1 validity mask, which arrives in bf16 like the activations. bf16 holds every integer only up to 256:
    a 341-token prompt summed to 340 or 342, so the short causal convolutions of the delta-rule and per-layer-embedding
    layers kept the wrong last three inputs, and the first generated token started from a shifted state. Prompts
    whose length happens to be representable (342, 644, every text prompt under 256, the chunk sizes themselves) were
    exact, which is why it showed up only with images. On a 341-token image prompt the decode steps then disagreed
    with a one-shot pass over the same tokens by up to 17 in the logits, and an fp32 CPU reference sided with the
    one-shot pass. The fix is one cast (`valid.float().sum(-1)`); [`tests/test_device_tiny.py`](tests/test_device_tiny.py)
    now checks 341- and 342-token prompts in bf16 (0.95 relative error before the fix, 7e-8 after). Count in an
    integer or fp32 type, and test prompt lengths above 256 that are odd. The same counting is in v0.1: there,
    decoding after such a prompt starts from a shifted state too; a single-pass readout (classification) is not
    affected.

## Precompiled graphs

Hugging Face repository:
[`avelin-ai/qwen4-35b-a3b-neuron-neff`](https://huggingface.co/avelin-ai/qwen4-35b-a3b-neuron-neff). It holds 212
NEFF files, 165 MB in total, for text, images and video, MTP and batches of 4 and 8. There are no model weights
inside: the weights are graph inputs.

The graphs are reusable only with all of the following unchanged:

- Neuron SDK 2.34 (`neuronx-cc` 2.29.16866, `torch-neuronx` 2.14.3.1);
- `inf2.24xlarge` (`trn1.32xlarge` has the same NeuronCore-v2, but we have not tested reuse there);
- this exact code: `src/qwen4_neuron.py`, `src/qwen4_device.py`, `src/qwen4_generate.py` and `src/qwen4_vision.py`
  byte for byte, because the cache key includes source line numbers (pitfall 9); 12 cores and the layer split
  4,4,4,4,3,…;
- chunk sizes {1, 2, 512, 1024, 2048}, Lmax 4 096 or 32 768, patch sizes {256, 1 024, 2 048, 4 096}, 4 or 8 batch
  slots, bf16.

The graphs for v0.1 stay in the same repository under the tag `v0.1`
(`hf download avelin-ai/qwen4-35b-a3b-neuron-neff --revision v0.1`).

Copy them into the compile cache before the first run:

```bash
hf download avelin-ai/qwen4-35b-a3b-neuron-neff --revision v0.2 --local-dir neff
(cd neff && sha256sum -c SHA256SUMS) && mkdir -p /tmp/neff_cache && cp -r neff/neff_cache/. /tmp/neff_cache/
```

**Verified:** on `inf2.24xlarge`, with these graphs copied into an empty cache, the three commands of the
[quick start](#quick-start) compiled nothing new and gave the same answers. The text run (`--mtp --tasks gen,bench`)
took 31 minutes instead of 49 when it compiled them itself; what remains is loading each graph onto its core the first time.

## Limitations and roadmap

- **Speed** (see the profile above):
  - NKI kernels for the chunked delta rule (a community kernel for Qwen3.5's GatedDeltaNet exists), for the
    block-grouped MoE, and for QSA over long contexts;
  - tensor parallelism across cores, since decode now runs the 40 layers one after another;
  - in-place cache updates: every step now rewrites the whole K/V cache, which is what makes the 32 768-token cache
    slow;
  - in batching, reading a new prompt while the other slots keep decoding, and MTP for batches;
  - the 5 ms per token the full port's graphs cost over the text-only ones.
- **Hardware:** the whole model has been measured only on `inf2.24xlarge`. `trn1.32xlarge` has the same core and
  should behave the same; we will add it when capacity allows. Trainium2 is untested.
- **Serving:** `run.py` is a test and benchmark driver; there is no HTTP server.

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
