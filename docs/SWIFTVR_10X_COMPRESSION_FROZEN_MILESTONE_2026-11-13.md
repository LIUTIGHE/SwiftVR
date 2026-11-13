# SwiftVR 10.15× Compute Compression — Frozen Research Milestone (2026-11-13)

> **Status: FROZEN / PAUSED.** This is a research handoff and archive, **not** a production release, an end-to-end 10× FPS claim, a demonstrated final 4K compute budget, or a claim that flicker is solved. No more training is authorized by this note.  
> **Repository owner:** `LIUTIGHE/SwiftVR` only; `H-oliday/SwiftVR` is an upstream, read-only reference.  
> **Historical mainline:** merged [fork PR #4](https://github.com/LIUTIGHE/SwiftVR/pull/4), commit `4a38a50e71fa0fff1c6a276f2cda02a4d227d15b`.  
> **M12 code and reports:** [fork Draft PR #5](https://github.com/LIUTIGHE/SwiftVR/pull/5), branch `research/m12-transformer-quality-recovery`. Its contents are archived, **not merged or asserted production-ready** at this milestone.

## 1. Executive conclusion and why the project is paused

The project started from the **one-step, causal streaming SwiftVR** implementation. Through prompt-free/no-time simplification, progressive DiT width/depth and MoE compression, and structurally slimmed ReAE decoding, we arrived at an estimated **572.193 GFLOPs per emitted 1080p-class output frame**, compared with the canonical Original SwiftVR **5809.544 GFLOPs**: **10.153× lower counted compute**, or **90.15% fewer counted FLOPs**.

The visual result is a **credible compute/quality Pareto candidate**, not an unchanged-quality model. User's informal visual scale on native full-origin custom playback was Original SwiftVR ~100, **M11-B30k + Original ReAE ~85**, and **M11-B30k + Slim100 ~80**. This is not a calibrated perceptual metric. The compact model loses some fine texture, with the larger remaining problem being inherited brightness oscillation plus occasional moving-detail jitter. A subsequent 6,000-update, 4-GPU Slim100 adaptation (actual **global batch 128**, not the planned 32) **slightly alleviated** visible brightness jumps, but did not remove them.

**Pause rationale (research prioritization):** the partner task is effectively **720p→2160p/4K, ×3 super-resolution**. At this quality/compute point, one-step diffusion is **not consistently visually dominant** over strong traditional/CNN approaches; in high-motion corner cases it can be less reliable. Do not confuse a compelling engineering compression result with proof of an end-user deployment advantage on this particular task. The project is paused to preserve the achievement and free research bandwidth, not because the 10.15× computation census was disproven.

## 2. Strict quantitative anchor: what the “10×” actually means

**Apples-to-apples counting contract:** output `1920×1080`, internally padded to **1920×1088**; `clip_len=24`, warmed steady-state streaming **MIDDLE** chunk, zero DiT overlap, SDPA, batch1 streaming, per **emitted output RGB frame**. Account for executed Linear/Conv and attention QK/AV MACs; **1 MAC = 2 FLOPs**. Counting excludes many elementwise, indexing, pixel-shuffle, I/O and CPU costs. Historical rows were collected at this same protocol; the final M11-B+Slim100 sum combines a runtime-audited M11-B DiT with previously audited encoder and analytical Slim100 Decoder. **No independently integrated full-system runtime profile has certified the exact 572.193 figure.**

| Configuration | Encoder GMAC/f | DiT GMAC/f | Decoder GMAC/f | System GFLOPs/f | Relative compute vs Original | Evidence / role |
|---|---:|---:|---:|---:|---:|---|
| **Original SwiftVR** | 42.278 | 2519.386 | 343.108 | **5809.544** | 1.00× | Canonical baseline |
| **Stage-A prompt-free/no-time + Original ReAE** | 42.278 | 2182.431 | 343.108 | **5135.635** | 1.13× | Original-family prompt/time simplification |
| **M8-A MoE + A1 compact** | 42.278 | 132.159 | 75.950 | **500.775** | 11.60× | Aggressive compute **but insufficient video texture quality** |
| **M11-B30k + A1 E99** | 42.278 | 145.596 | 75.950 | **527.648** | 11.01× | D0 controlled decoder failure reference |
| **M11-B30k + Original ReAE** | 42.278 | 145.596 | 343.108 | **1061.963** | 5.47× | Same Transformer, high-detail decoder reference |
| **M11-B30k + Slim100** | 42.278 | 145.596 | 98.223 | **572.193** | **10.15×** | **Final preferred candidate, pending integrated profile and quality certification** |

Computations: `2 × (42.278 + 2519.386 + 343.108) = 5809.544`; `2 × (42.278 + 145.5955968 + 98.2228992) = 572.192992`; `5809.544 / 572.192992 = 10.1531`. Approximate DiT-only reduction: `2519.386 / 145.5956 = 17.30×`; Original vs Slim100 Decoder: `343.108 / 98.2229 = 3.49×`.

**Do not call this 10× measured FPS, latency, energy or memory improvement.** The actual **720p input → 3840×2160 output** visual benchmark has higher resolution and computational cost than the **1920×1088 output** compute census. No measured full-system 4K throughput/latency claim follows from the table. Do not compare this MAC ratio directly with upstream README hardware FPS under different conditions.

Grounding: `tools/profile_compression_progress.py`, `docs/stage_a_audit.md`, `docs/stage_b_tiny_decoder.md`, `docs/m11_transformer_budget_gate.md`, `tools/profile_reae_slim_macs.py`, `docs/M11B_TRANSFORMER_V1_MILESTONE.md`.

## 3. Engineering evolution: which decisions created the 10×

### A. Fork, instrumentation, and faithful teacher/student contract (July–August 2026)

- Work was deliberately isolated in `LIUTIGHE/SwiftVR`; [PR #1](https://github.com/LIUTIGHE/SwiftVR/pull/1) added a **prompt-free DiT scaffold** replacing empty-prompt cross-attention with a zero-initialized content-dependent low-rank residual adapter, preserving self-attention/FFN/RoPE and output behavior at initialization. [PR #2](https://github.com/LIUTIGHE/SwiftVR/pull/2) expanded its training; [PR #3](https://github.com/LIUTIGHE/SwiftVR/pull/3) added aligned triplet LR/HQ/HR video data with `T=4k+1` temporal/scale/crop contracts.
- The long [PR #4](https://github.com/LIUTIGHE/SwiftVR/pull/4) established training, inference, profiling, and experiment history. Its historical milestone snapshot was also preserved as `milestone/m11b30k-transformer-v1`.
- Distillation operated on **conditional-teacher velocity/endpoint targets** on matched inputs, not independently sampled outputs. Prompt-free / no-time transformations removed unused text/time conditioning paths while preserving one-step inference and ReAE/streaming semantics.
- Critical profiling lesson: **QKV/Output projections and FFN dense linear algebra were a major compute bottleneck, not just the quadratic attention kernel**. Attention backend optimizations alone cannot deliver a 10× architecture-level FLOP reduction. Canonical streaming MAC accounting was separated from visual evaluation and GPU wall-clock timing.
- Stage-A's reported `5.136T` from Original `5.810T` was a useful low-risk reduction **but not the main 10× breakthrough**.

### B. ReAE decoder research: favor structurally faithful slimness over maximal compression

- Original ReAE encoder/decoder operates on **48-channel deterministic video latents**, spatial `/16`, temporal `/4`. Video reconstruction involves causal memory, two temporal `×2` growth steps, spatial reconstruction and **three warm-up frames**. Avoid describing it as a stochastic Gaussian VAE.
- Early **Tiny Conditional Decoder**, structured channel sparsity and successive ResizeConv/factorized decoder experiments investigated cost/quality tradeoffs. Some variants saved more MACs but introduced spatial artifacts or phase-specific detail loss. The M9 **A1 E99** ultimately cost only **~75.950 GMAC/frame**, but left unacceptable weak temporal phases on difficult native video.
- An alternative pre-trained **Slim100** is a **structured subnetwork of Original ReAE topology**, preserving its MemBlocks and TGrow temporal organization while shrinking interface channels from `[512,256,128,64]` to `[256,128,64,64]`. Its audited analytical cost is **98.2228992 GMAC/frame**. Historical teacher-latent validation gave ~36.65 dB / 0.9715 SSIM **against the Original ReAE decoder**, not true HR GT, not final M11-B native video.
- **Final choice:** pay ~22.27 additional GMAC/frame relative to A1 to preserve more temporal decoding behavior and fine texture. This **Pareto choice** matters more than claiming the absolute smallest decoder.

### C. DiT compression and training infrastructure: from dense teacher to active MoE

- Progressive width/depth compression passed through Stage-B2A/B2B and multiple generations of compact DiT. Knowledge transfer retained canonical velocity targets, used intermediate trained checkpoints rather than fresh random full starts where possible, and separated architecture initialization, cached teacher targets, training, and exact artifact provenance.
- The MoE route reduced **active** FFN compute relative to dense capacity while maintaining shared and routed experts. M8-A established a strong compute baseline: **D1024 / L20 / H8**, 12 routed experts with top-2 active, shared expert width1024, routed expert width256, ~**500.8G system with A1**. This was **not** a visual-quality pass.
- Model compression was not a monotonic sequence of deleting layers. M10 attempted **HF/temporal recovery**, endpoint/teacher supervision, and layer-selection-based alternatives under fixed compute; prior results and visual assessments did not justify promoting these as a final solution. M8 task GT/perceptual post-training and attempted GAN refinements also showed the difference between better val13 distortion metrics and truly better native moving texture.
- **M11-B** intentionally reallocated a small amount of compute to FFN capacity rather than pushing minimal theoretical FLOPs: keep **20 layers, hidden1024, 8 heads, 12 routed experts/top2, shared1024**, but grow each routed expert from **256→576**. Runtime audited activated DiT cost **145.5955968 GMAC/frame**, with **415,564,480 total parameters**, **179,314,880 active**. With A1, whole-system **527.648G** passed the architecture MAC gate. The authoritative trained bootstrap checkpoint is **step30,000**, not an initializer or step3000.
- **Crucial controlled result:** M11-B30k decoded with **Original ReAE** retains substantially more fine texture than the **same M11-B30k latent decoded with A1 E99**. The severe P0/P3 A1 degradation is decoder-associated, not proof that M11-B's transformer alone destroyed those details. The full original SwiftVR and M11-B+Original both exhibit visible brightness oscillation; its cause has **not** been uniquely localized.

### D. M12: select mature Slim100 and perform one bounded temporal adaptation

- M12-1 kept the trained **M11-B30k Transformer and Original Encoder** fixed, substituted the existing Slim100 checkpoint without architectural change, and evaluated **full-origin Wetland1/Mangrove1** with a lossless native ROI four-way.
- User qualitative ordering on that gate: **Original ~100**, **M11-B+Original ~85**, **M11-B+Slim100 ~80**. Transformer and decoder each contribute modest spatial detail loss; these losses stack perceptually. Slim100's additional loss compared with the same-latent Original Decoder is modest, not the earlier A1 disaster.
- Main **Wetland1 failure**: around frame **163** the real source cuts from stable distant aerial video to close fast fly-over. The large frame162→163 content/luminance jump is **not** a decoder error. The **173–248** high-motion region exhibits recurring alternating brightness and fine-detail jitter, common to some extent to both decoders; Slim100 additionally shows phase-dependent high-frequency weakening, notably P0.
- M12-2 independently trained only Slim100, initialized from the existing checkpoint, with **frozen M11-B/Encoder** and same-latent **Original ReAE detail teacher**. Loss terms: robust teacher RGB, teacher high-frequency/perceptual, and **GT-relative low-frequency luminance residual temporal derivative**, with conservative GT-histogram scene-cut-pair masking; no naive raw temporal smoothing.
- User successfully trained **6,000 DDP optimizer steps**, reported **global batch 128** (the earlier planned example was batch32). Train last-step `loss≈0.01794`, `GT-relative-luma-temporal-L1≈0.01290`, finite gradient norm `≈0.1024`. **These per-batch training logs do not prove quality gains.** Native 6k Wetland1 four-way generated; **user saw slight relief in brightness jumping but visible residual flicker**. No quantified matched old/new Slim100 temporal GT improvement or accepted phase-stable checkpoint was established.

## 4. What we proved, and what we did not

**Established as an engineering result:**
1. One-step/causal streaming system retains the original ReAE Encoder and I/O/temporal chunk contracts, while the DiT and Decoder are substantially smaller.
2. The ~10.15× figure follows a **consistent 1080p-class compute-counting convention**, though the final full-system integrated pass remains pending.
3. Using a mature, structurally slim ReAE-family decoder gives a markedly better native texture/temporal quality tradeoff than the older aggressively compressed A1 at lower system compute than Original Decoder.
4. Server-run matching and native playback isolate important sources of quality loss: **Transformer detail loss**, **additional Decoder detail loss**, and **shared/inherited temporal symptoms**.
5. A large GT-relative temporal fine-tune slightly improved observed Wetland1 flicker but did **not** solve the shared failure.

**Not proved / explicitly must not claim:**
- 10× FPS, wall-clock inference, GPU energy or memory; 572G is a **1080p-class FLOPs estimate**, not the 4K video workload.
- Equivalent/better spatial video quality vs Original SwiftVR or traditional/CNN SR; 100/85/80 is **subjective**.
- Clean/steady quality across all motion regimes, a solved 2-frame luminance flicker, or unique blame on TGrow, ReAE, or the Transformer.
- GT PSNR/SSIM/LPIPS on custom Wetland1/Mangrove1: no strictly paired ×3 HR GT was provided.
- Robust AISR/TinyCNN **frame-accurate** comparison: its reference file has **250 decoded frames** versus 249 for SwiftVR and the existing length-normalized index path skips AISR decoded frame125; PTS alignment/location of extra frame was **not verified**.
- Proof of universal/shared codec generalization: Slim100 was trained primarily on restoration `z_SR`, not broadly across clean/degradation tasks.
- Thorough CI, an integrated full-system profiler pass for final Slim100, or production-ready stable real-time deployment.

## 5. Frozen artifacts and provenance: do not overwrite

All paths below are **historically reported server paths**, **not** files contained in Git. Verify existence and checkpoint hashes on the offline server before any future use. Server root historically `/data1/a/SwiftVR`; repo in GitHub does not contain giant model weights, cache payloads, or generated videos.

| Artifact | Identity and role |
|---|---|
| `checkpoints/` | Complete **Original SwiftVR** reference; distinct model family/config from M11B |
| `checkpoints_prompt_free_no_time/reae.safetensors` | **Frozen ReAE Encoder** + Original-family decoder reference for M11B paths |
| `outputs/b2b/m11b_stagea_ultra_bootstrap30k_v1/checkpoints/step_00030000` | **Primary M11-B30k compressed Transformer**, with `transformer/{config.json,diffusion_pytorch_model.safetensors}` |
| `outputs/stage_b1_reae_slim100_teacher_distill/checkpoints/epoch_050_step_00012400/tiny_decoder` | **Pre-M12 mature Slim100 baseline**; `{config.json,model.safetensors}` |
| `outputs/m11b/M12-S2-SlimTemporal/ddp4_6k_v1/checkpoints/step_00006000/tiny_decoder` | **M12-2 6k adapted Slim100**; visual flicker slightly improved but **not fully stabilized** |
| `outputs/b2b/m9a1_factorized_m8a30k/checkpoints/epoch_099_step_00024552/tiny_decoder` | Historical M9-A1 E99 compact Decoder, **negative temporal texture reference** |
| `outputs/m11b/M11B-S1-D1/{legacy_train_full,ultra_train_full,legacy_val13}` | Immutable **15,896 + 20,088 + 13** paired M11-B `z_SR`/GT views, verified by `plan.json` and `metadata.json` |
| `outputs/custom/p1_reference_v1/reference.json` | Fixed full-origin Original SwiftVR/AISR comparison bank, fingerprinted source references |
| `outputs/m11b/M11B30K_OriginalDecoder_Comparison/Wetland1/M11B_Original/png` | SAME-M11B latent + Original Decoder full-origin Wetland1 reference |
| `outputs/m11b/M12_Slim100_C24/Wetland1/png` | Unadapted Slim100 249-frame result |
| `outputs/m11b/M12_Slim100_Temporal6k_C24/Wetland1/{png,provenance.json}` | Adapted Slim100 249-frame result; four-way under `.../fourway/Wetland1/native_fourway.mkv` |

Two test sources:
- `../data/yuv_S_10bit/720p_mp4/S5_Wetland1_1920x1080p444_10bit.mp4`
- `../data/yuv_S_10bit/720p_mp4/S5_Mangrove1_1920x1080p444_10bit.mp4`

**Do not assume geometry from source filename alone**: inspected decoded source/output sizes determine the actual ×3 pipeline. The 2026-11-05 Wetland four-way reported **249 frames, 30 FPS, native output 3840×2160**, crop `(960,540,960,960)`. The source bank has its own size/mtime/checksum and inference settings.

**Git snapshots:** 
- [PR #1](https://github.com/LIUTIGHE/SwiftVR/pull/1), [PR #2](https://github.com/LIUTIGHE/SwiftVR/pull/2), [PR #3](https://github.com/LIUTIGHE/SwiftVR/pull/3) — early development, all merged in personal fork.
- [PR #4](https://github.com/LIUTIGHE/SwiftVR/pull/4) — 614-commit historical training/architecture branch, merged into **fork main**, preserve historical lineage.
- [PR #5](https://github.com/LIUTIGHE/SwiftVR/pull/5) — M12 quality/gate code, **Draft and not merged** at freeze time. Keep it intact.
- **Frozen source snapshot:** fork branch [`milestone/swiftvr-10x-2026-11-13`](https://github.com/LIUTIGHE/SwiftVR/tree/milestone/swiftvr-10x-2026-11-13). This is the long-term resumption entrypoint; preserve it even if the working PR later advances. It contains code/docs only, not server checkpoint binaries.
- [M11B Transformer milestone](./M11B_TRANSFORMER_V1_MILESTONE.md) and [M12 roadmap](./M12_TRANSFORMER_QUALITY_ROADMAP.md) provide lower-level operational detail. Other stage records: `docs/stage_a_audit.md`, `docs/stage_b_tiny_decoder.md`, `docs/shared_video_autoencoder.md`, `docs/m10_backbone_recovery.md`, `docs/m11_transformer_budget_gate.md`, `docs/m11b_s1_d0.md`, `docs/m11b_s1_d1.md`, `docs/m11b_s1_t1b.md`, `docs/REPOSITORY_LIFECYCLE.md`.

## 6. Restart recipe: verify in hours, not weeks

**First action on returning:** read this document, M11B V1 milestone, and M12 roadmap. Verify exact Git branch/commit and server checkpoint provenance. Preserve old outputs; do not change source-hash-locked historical trainers or begin by re-running cache generation.

### A. Inspect the existing outputs and trained weights first (read-only)

```bash
cd /data1/a/SwiftVR
conda activate swiftvr

M11B=outputs/b2b/m11b_stagea_ultra_bootstrap30k_v1/checkpoints/step_00030000
SLIM0=outputs/stage_b1_reae_slim100_teacher_distill/checkpoints/epoch_050_step_00012400/tiny_decoder
SLIM6=outputs/m11b/M12-S2-SlimTemporal/ddp4_6k_v1/checkpoints/step_00006000/tiny_decoder

test -f "$M11B/transformer/diffusion_pytorch_model.safetensors"
test -f "$SLIM0/model.safetensors"
test -f "$SLIM6/model.safetensors"

# Expected archived validation artifacts; don't regenerate unless absent.
ls outputs/m11b/M12_Slim100_C24/fourway/Wetland1
ls outputs/m11b/M12_Slim100_Temporal6k_C24/fourway/Wetland1
```

### B. If necessary, generate a NEW direct full-origin inference (never overwrite)

```bash
CUDA_VISIBLE_DEVICES=0 python scripts/inference_custom_components.py \
  --input ../data/yuv_S_10bit/720p_mp4/S5_Wetland1_1920x1080p444_10bit.mp4 \
  --output outputs/m11b/RESUME_Wetland1_M11B_Slim100_NEW/png \
  --base-checkpoint checkpoints_prompt_free_no_time \
  --transformer-checkpoint "$M11B" --transformer-type moe \
  --decoder-type slim --decoder-checkpoint "$SLIM6" \
  --upscale 3 --clip-len 24 --dit-overlap 0 \
  --attention-backend sdpa --dtype bfloat16 --png
```

**Always start at frame0** to preserve causal warm-up and temporal phase. The intended test protocol uses **249 emitted output frames**, `phase=(global_output_frame+3)%4`, native ROI `960,540,960,960`; Wetland1 **245/P0** vs **248/P3** are useful texture snapshots. For high-motion flicker inspect **173–248**, and exclude the *real* shot boundary ~162→163 when computing adjacent-frame error. Maintain C24/zero-overlap settings. If a model/checkpoint or reference file differs, create a new output and record hash/settings; do not force overwrite prior results.

### C. If objective comparability is needed, run a *single* controlled audit

Use `tools/m11b_s1_d0.py frames` separately with the **unadapted** and **6k** Slim PNGs versus **the same M11-B+Original Decoder** PNGs, `--start 173 --end 248 --roi 960,540,960,960 --phase-offset 3`. It reports per-phase luma, low-/high-frequency divergence and energy. It is **not** a GT-correctness score, a motion-warped flicker metric, or evidence of a unique causal layer. If outputs are already sufficient for a decision, skip rerunning diagnostics.

### D. Optional compute certification before publication/deployment claims

For an independently repeatable number, rerun canonical MIDDLE streaming audit with exact checkpoint identities, output padded **1920×1088**, `clip_len=24`, `dit_overlap=0`, and compare the **component sum** to `tools/profile_compression_progress.py` and `tools/profile_reae_slim_macs.py`. State runtime *measured* latency separately. Never substitute 3840×2160 inference time into the 1080p GFLOP table.

## 7. Technical lessons worth transferring to future projects

1. **Profile first, optimize actual arithmetic:** on DiT, linear QKV/Out and FFN can dominate even when attention has quadratic asymptotics. Structured model reduction is often higher leverage than attention-kernel micro-optimization.
2. **Separate compute optimization from quality recovery:** prune/route/initialize/freeze distinct modules; use same-latent controlled decoder tests to avoid false attribution.
3. **Compression is a Pareto search, not an unconditional minimization:** M11-B spent more FFN compute than M8 to improve capacity; Slim100 spent more Decoder compute than A1 to save moving textures.
4. **Preserve temporal topology and origin:** causal `T=4k+1`, `/4` time compression and `TGrow` phases make single-frame test crops inadequate. Native long-video checks and shot-change awareness are essential.
5. **Never equate loss/PSNR improvements with true perceptual temporal improvements:** T1 and GAN/post-training branches documented that lower distortion or teacher match can worsen texture and flicker.
6. **Separate inherited artifacts from compression-induced artifacts:** an issue seen in the Original reference cannot honestly be presented as introduced exclusively by the compact decoder.
7. **Good research engineering is reusable:** immutable caches, exact train/view/checkpoint hash lineage, safe DDP resume, fixed full-video source origins, lossless native ROI video, and explicit positive/negative controls shortened later experiments substantially.

## 8. If we revisit: smallest high-value research agenda (not an instruction to run now)

**Priority 0:** Re-evaluate whether the deployment task truly benefits from diffusion over TinyCNN/classical SR at **the same output quality, runtime and motion regime**. If visual superiority is not robust for ×3 720p→4K, prefer redirecting the research rather than optimizing this deployment by default.

**Priority 1 (only if justified):** establish the source of inherited two-frame flicker with a clean-video ReAE Encoder→Original Decoder round-trip and a GT/shot-aware motion analysis. Determine whether the dominant problem is in latent dynamics, time-upsample/causal state, or their interaction **before** another long Slim100 teacher distillation.

**Priority 2:** controlled Transformer endpoint/detail refinement and a small joint Transformer–Slim decoder adaption under the **same ~572G topology**, with Wetland1 and Mangrove1 native playback as hard gates. Preserve no-train references and avoid naive temporal averaging. Only promote a checkpoint if motion stability improves with no notable texture flattening.

**Priority 3:** independently certify full-system computational count, actual FPS and end-to-end memory at both canonical 1080p compute geometry and the *real* 4K output scenario.

**Do not automatically resume long GPU runs.** The next investigator should start from archived checkpoint/video evidence, not from the newest trainer.

---

**One-line archival claim:** *SwiftVR's one-step streaming video restoration was compressed from ~5.81 TFLOPs to a ~0.572 TFLOPs-per-emitted-1080p-frame candidate (10.15× counted-compute reduction), primarily through prompt-free/no-time simplification, sparsely activated compressed DiT and ReAE-topology-preserving Slim100 decoding; most temporal behavior and useful spatial quality remained, with residual high-motion flicker and perceptible fine-detail loss. The system-level compute/visual milestone is recorded; no 10× end-to-end speedup or equivalent Original/4K quality is claimed.*
