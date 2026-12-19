# LiliPixel-V1-190M port plan

Working notes for porting [LiliPixel-V1-190M](https://huggingface.co/Pinkstack/LiliPixel-V1-190M)
to stable-diffusion.cpp. Reference Python: the two files shipped in the model
repo (already downloaded, no diffusers needed):

- `/home/pi/projects/rd-flow/models/LiliPixel-V1-190M/transformer/diffusion_pytorch_model.safetensors`
  (762 MB F32, 211 tensors, `inner.` prefix) + `config.json`
- `/home/pi/projects/rd-flow/models/LiliPixel-V1-190M/pipeline.py` — standalone
  `PixelArtDiT` net + `generate()` Euler loop (the diffusers wrapper is optional)
- Text encoder `MongoDB/voyage-4-nano` in
  `/home/pi/projects/rd-flow/models/voyage-4-nano/` — Qwen3-0.6B (12 layers,
  hidden 1024, 16 q heads / 8 kv heads, head_dim 128, qk_norm, rope_theta 1e6,
  tied embeddings, vocab 151936), **bidirectional attention** (custom
  `modeling_qwen3_bidirectional.py`), final norm then a bias-free
  `linear.weight [2048, 1024]` head. Standard Qwen BPE tokenizer
  (`tokenizer.json`).

`rd_flow_64` is the template: also a pixel-space RGBA DiT (geometry `{1, 4, 4}`,
`fake_vae`, FLOW_PRED, Euler/discrete) with an LLM prompt reader. LiliPixel is
substantially **simpler** than RD Flow: no windows, no conv-MLP, no merge/split,
no palette/pointer head, no self-conditioning, no shift, batch-2 CFG.

## Branch strategy

The remote branch `lili-pixel-v1-190m` is based on current fork master, which
has no rd-flow-64 code (rd flow is pending an upstream merge and will likely be
squashed). All LiliPixel work therefore happens on local branch
**`lili-pixel-v1-190m-temp`**, based on the rd-flow-64 tip (`a3e2086`), with
**no commits until the code works**. Once rd flow lands on master, we rebase the
temp branch, resolve the handful of conflicts (`dit.cpp`, `llm_conditioner.cpp`,
`common.cpp`, docs), and squash onto `lili-pixel-v1-190m` for the PR.

## What the model is

Single-stream DiT (24 layers, dim 768, 16 heads, MLP 2304) that denoises
**RGBA pixels directly** (values in [-1, 1], no VAE). Square canvases only:
16, 32, 64. Patch size 1 for 16/32, 2 for 64 (`patch_for(H)`), each patch size
has its own `x_projs.{p}` / `outs.{p}`; transformer body is shared. Sequence =
96 text tokens ++ image patch tokens, full self-attention (max ~1120 tokens —
cheap on CPU). Rectified flow, Euler, 30 steps (16/32) or 50 (64), CFG 3.0.

Forward (`pipeline.py PixelArtDiT.forward`):

1. `img = x_projs[p](patchify(x, p))`.
2. `txt = txt_proj(txt_norm(enc_feats))` (RMSNorm on 2048-d, Linear 2048→768);
   padded positions replaced by learned `pad_emb`; unconditional rows (the
   `drop` flag) replaced wholesale by learned `null_txt [96, 768]`.
3. `cond = time_mlp(timestep_embedding(t*1000)) + mean_pooled(txt over valid
   tokens) + res_emb[size_idx]`; `mod = Linear(768, 6*768)(silu(cond))`.
4. 24 blocks: `h = norm1(x)*(1+sc)+sh` (sh/sc from mod rows 0/1 **plus a
   per-block learned `table[6, 768]`**), fused `qkv` (no bias), rotate-half RoPE
   in f32, SDPA, gate by `g1`; SwiGLU MLP (`fc1`/`fc3`/`fc2`, no bias) gated by
   `g2`.
5. `norm_out`, drop the 96 text tokens, `outs[p]` (with bias), unpatchify.

RoPE (`build_rope`): head_dim 48 → n_freq 12. Text token i gets
(y, x) = (-(i+1), 0); image patch token gets (y, x) = pixel coords of the patch
centre (`arange(n)*p + (p-1)/2`). Angles are `cat([y_ang, x_ang])` and each
half is **duplicated** (`cat([cos, cos])`) to fill 48 dims, applied
rotate-half-style. Same pe for all batches; depends only on (n, p).

CFG: batch doubling, unconditional branch = `drop` flag (model swaps in
`null_txt`). Velocity guidance `v = vu + g*(vc - vu)`; conditional first half,
unconditional second half.

Sampler (`pipeline.py generate` / diffusers wrapper): `FlowMatchEulerDiscrete-
Scheduler`, shift 1.0 → sigmas `linspace(1, 0)` (steps+1); model called with
`t = sigma` in [0, 1]; Euler `x += (sigma_next - sigma) * v`. Init `randn
(B, 4, S, S)` f32. Decode: `clamp(-1,1) → *127.5 + 127.5 → uint8 RGBA`.

Prompting notes for docs/tests: 16/32 sprites want ", transparent background"
appended; 64 scenes optionally "realistic photo, " prefix; max 96 tokens;
negative prompt is meaningless (CFG uses the learned null caption).

## Environment

- CPU-only box, 8 cores. Golden reference venv: `/home/pi/venvs/rdflow-ref`
  (torch 2.15+cpu, transformers 5.24.1; the shipped `modeling_qwen3_bidirectional.py`
  has a transformers-5 compat shim, and `pipeline.py`'s standalone path needs no
  diffusers at all).
- No commits until there is working code (per steering). Branch
  `lili-pixel-v1-190m` (tracks remote, based on current master).

## Plan (mirrors the rd_flow_64 checklist)

### Step 0 — golden reference dumps

Script (outside the repo, like `rd-flow-64/ref`) that loads the standalone
`pipeline.py` net in f32 and the voyage encoder via transformers, then dumps:

- text features `[96, 2048]` + mask for 2-3 prompts (parity target for the TE);
- one DiT forward for a fixed noise `x`, `t`, feats, mask, `drop` pair
  (batch 2, conditional first) → `v` (parity target for the net);
- a full `generate()` trajectory (per-step `x`, per-step `v`) for a fixed seed
  (parity target for the sampler);
- decoded RGBA of that run (end-to-end sanity picture).

### Step 1 — registration and detection

- `VERSION_LILI_PIXEL` + helper in `src/model.h`.
- Weight detection in `ModelLoader::get_sd_version()`: keyed on
  `inner.null_txt` + `inner.x_projs.1.weight` + `inner.blocks.0.table`
  (distinctive; nothing else in the wild has these).
- `lili_pixel_definitions()` in the registry; geometry `{1, 4, 4}`,
  `is_dit`, `fake_vae`, `FLOW_PRED`, Euler/discrete, id `lilipixel`,
  default cfg 3.0, default steps left to CLI.
- Name conversion (`src/name_conversion.cpp`): keep checkpoint names as-is or
  strip `inner.` — decide at implementation; the runner should accept both
  prefixed (`model.diffusion_model.*`) and bare, like `rd_flow.cpp`.
- Weights load straight from the shipped safetensors (no GGUF conversion
  needed for the parity phase, same as rd_flow).

### Step 2 — prompt reader (voyage-4-nano)

`LLMEmbedder` additions, modelled on the RD-Flow Qwen3-VL branch:

- arch `LLMArch::QWEN3` (already exists; the checkpoint names are the stock
  Qwen3 layout `model.layers.N.*`, so **no name-munging needed** — unlike
  rd-flow the `model.` level is present) with `bidirectional = true`,
  `qk_norm = true`, unfused q/k/v, rope_theta 1e6, no lm_head.
- After the final norm tap (`out_layers = {num_layers + 1}`), apply the
  `linear [2048, 1024]` head. Simplest: host matmul over the returned
  `[L, 1024]` (L ≤ 96 — trivial cost), keeping the graph untouched. Weight
  comes from `linear.weight` in the same `--llm` file.
- Raw caption tokens (no chat template, no BOS tricks — verify token counts
  against HF tokenizer in the dump), pad/truncate to exactly **96**, mask in
  `c_vector` (MiniT2I recipe). Do **not** zero features here; the DiT does its
  own `pad_emb` replacement and mean-pool over valid tokens — pass the mask
  through like rd_flow does.
- Tokenizer: Qwen BPE via existing `tokenizer.json` support.

Parity target: features `[96, 2048]` + mask vs the Step-0 dump (rd_flow text
parity hit ~1e-4; expect similar with f32 vs the reference's f32 here — the
reference encoder run should be forced to f32 for the dump).

### Step 3 — DiT runner (`src/model/diffusion/lili_pixel.hpp`)

New runner in the rd_flow.hpp style, config from `transformer/config.json`
hardcoded defaults (dim 768, 24 layers, patch_small 1, patch_large 2,
large_from 64, text_len 96, enc_dim 2048). Blocks needed — all already exist
in some form in this repo (PixArt-style adaLN, rotate-half rope, SwiGLU):

- `timestep_embedding(t*1000, 768)` = `cat([cos, sin])` of
  `t*1000 * exp(-log(10000)*arange(384)/384)` — compute **on host** and feed
  as an input (same trick as rd_flow, avoids ordering mismatches).
- `build_rope`: host-built cos/sin `[48, seq, ...]` per (p, n) — text rows at
  negative-y positions, image rows at patch centres, halves duplicated. Feed as
  inputs; apply rotate-half manually (same helper as rd_flow's window rope).
- Patchify/unpatchify: reshape/permute only. Image tensors in sd layout are
  `[x, y, c, B]` → token view via `ggml_permute(img, 1, 2, 0, 3)` (the rd_flow
  axis-order lesson applies).
- Patch size selection: `p = (H >= 64) ? 2 : 1`, weights `x_projs.{p}`/
  `outs.{p}`; H from the canvas. Resolution embedding index = {16:0, 32:1,
  64:2}.
- Conditioning: `cond = time_mlp(t_emb) + mask-mean(txt) + res_emb`; `mod`
  → 6 chunks; per-block `table` add; gate/residual as in the pipeline code.
  RMSNorm and rope math in f32 like the reference.
- CFG: the runner takes an extra flag (new `LiliPixelDiffusionExtra` in
  `src/model/diffusion/model.hpp`, like `RDFlowDiffusionExtra`) marking
  "unconditional branch → use `null_txt`". `predict_diffusion` dispatch in
  `src/dgl/models/dit.cpp`. The op/template builds the doubled batch from
  positive + negative conditions; the negative branch's *text* is ignored
  (CLI negative prompt is a no-op for this model — document it).

Parity harness `/home/pi/scratch/lili_pixel_parity.cpp` (rd_flow_parity.cpp
pattern, same link line): feed the golden `x/t/feats/mask/drop`, diff `v`.
Target: fp32 noise-level agreement (~1e-4, nmis 0).

### Step 4 — sampler / pipeline wiring

The sampling loop here is plain flow-Euler with shift 1 and uniform sigmas —
**no dedicated op should be needed** (unlike rd_flow::sample). Check whether
the standard `EULER_DISCRETE` + `FLOW_PRED` path already reproduces
`x += (sigma_next - sigma) * v` with `t = sigma` input scaling; if the t-scale
or sigma table differs, adjust via `ModelSamplingPolicy` or a thin variant,
not a new op.

- `image_pixel` entry (PiD/MiniT2I/Iris/rd_flow precedent): canvas pinned per
  resolution — needs a way to pick 16/32/64. Smallest approach: derive from a
  CLI `--width/--height` (validate square ∈ {16,32,64}), template
  `image_pixel.dgl` branch for lilipixel skips `add_noise`-time latent scaling
  and the `affine(x, 0.5, 0.5)` like rd_flow's branch.
- Output: fake-VAE decode = the model's own clamp/round path; keep RGBA
  (16/32 have real alpha; 64 is opaque).
- Defaults: cfg 3.0, steps 30/16/32 → 30 for 16/32 and 50 for 64 (or require
  explicit `--steps`).

### Step 5 — end-to-end + docs

- CPU run comparable to Step-0's full trajectory (expect the usual chaos floor
  on images; per-step v parity is the real check).
- CLI: `--model transformer/diffusion_pytorch_model.safetensors --llm
  voyage model.safetensors --tokenizer tokenizer.json`.
- `docs/models/lilipixel.md`: sizes, prompting rules (transparent background
  suffix, realistic prefix), licence (weights: openmdw-1.1; encoder: check
  Voyage terms), CFG/negative-prompt caveat, batch-of-4 recommendation.

## Differences from rd_flow_64 worth remembering

| aspect | rd_flow_64 | LiliPixel |
|---|---|---|
| seq len | 4096+ (windows) | ≤ 1120, plain full attention |
| CFG uncond | zeroed text mask | learned `null_txt` swap (`drop` flag) |
| patchify | fixed 8→d0 inp | p ∈ {1, 2} by resolution, two proj/out pairs |
| text tokens in stream | yes (adapter) | yes, with negative-y rope rows + `pad_emb` |
| conditioning pool | style/source/registers | mean-pooled text + resolution embedding |
| sampler | custom op (palette state) | plain flow-Euler, shift 1 |
| TE | Qwen3-VL-4B 27 layers, name strip | Qwen3-0.6B 12 layers bidirectional + 1024→2048 head |
| precision | f32 activations forced | weights F32; keep f32 for parity, bf16 likely fine |

## Risks / open questions

- **t-scale check**: confirm what sigma/t the standard Euler path feeds the
  model (some paths pass t in [0, 1000]); the net wants sigma ∈ [0, 1] and
  multiplies by 1000 itself.
- **Rope duplication quirk**: the doubled angle halves + rotate-half must be
  reproduced exactly; validate against a single-block golden dump before the
  full 24-layer harness.
- **Transformers version drift** for the golden TE dump: force f32 and record
  token ids; if 5.24's Qwen3 path differs, pin the dump generation and note it.
- Attention memory at 64x64: 1120 tokens × 16 heads × f32 is small (~80 MB per
  batch element) — no windowing needed even on CPU.
- Seed parity: `torch.randn(B, 4, S, S)` f32 — repo has a torch-compatible
  MT19937RNG; only needed for exact reproduction, not visual parity.
## Status (complete, pending PR)

All steps done on branch `lili-pixel-v1-190m-temp` (based on `rd-flow-64`
tip `a3e2086`; see "Branch strategy" above).

**Numerical parity** (`/home/pi/scratch/lili_parity.cpp`, goldens in
`/home/pi/models/lilipixel/ref/`): stage-by-stage comparison against
`dump_net.py` intermediates for conditional cases a1 (32²), b (64², patch 2),
c (16²) and the unconditional (learned `null_txt`) branch. All intermediates
(t_emb, txt_in, img_in, pooled, cond, mod, blocks 0/1/23) and final v match
with max_abs ≤ 3.1e-05; final v max_abs ≤ 8.5e-06, zero mismatches.

**End-to-end**: `sd-cli` produces correct sprites/scenes at 16/32/64
(8–30 steps, cfg 3.0, ~41 s for 32²/8 steps on 8-core CPU).

**Bugs found and fixed while reaching parity** (kept for the record):
- `LILI_PIXEL_FLOW_PRED` inserted before `PREDICTION_COUNT` without extending
  `prediction_to_str` → null-string crash for *all* models.
- Rope tables: tensor `[n_freq, 1, seq, 1]` is column-major — per-token rows
  start at `token * half`, and the row layout is `[cos(y·inv), cos(x·inv)]`
  (y-half then x-half), not `[cos(y); cos(x)]` j-major.
- Masked positions of padded caption rows must be replaced with `pad_emb`
  (reference `torch.where`), not left as projected garbage; ggml elementwise
  ops here need pre-expanded extents (no scalar broadcast for `[768,1,1] × [1,96,1]`).
- `LiliPixelFlowDenoiser` emits an exact uniform sigma ladder 1→0; the stock
  `DiscreteScheduler` quantizes to the 0..999 grid and drifts from the reference.
- Unconditional branch is signalled by an all-zero text mask (CFG uncond rows);
  the runner substitutes the learned `null_txt` stream and pools over all 96 rows.

**Debug hooks**: the temporary `LP_DUMP_STAGES` stage-dump instrumentation was
removed before commit (matching the rd-flow precedent).
