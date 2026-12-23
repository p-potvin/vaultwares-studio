<!-- v1.0.0 -->
# Splatting options before training the 19 Sep COLMAP bundle — Tue, 17 Nov 2026

Question: before spending on the 19 Sep job, is there a better pipeline than
what we run today?

## Where we actually are

| stage | today | known problem (our own evidence) |
|---|---|---|
| poses / seed | DA3-Streaming (ZeroGPU, free) | depth cut at 15 units → no far scenery; max/p95 seed radius 1.4 vs COLMAP 4.8 (HANDOFF-20260919 §2) |
| poses / seed, alt | COLMAP 3.9.1, calibrated, cpu-upgrade | works (1600/1600 registered) but the mapper took 548 of 690 min |
| training | nerfstudio splatfacto, gsplat 1.4.0, torch 2.1 | no MCMC; haze tracks iterations-per-view; `cull_alpha_thresh 0.05` culls faint far gaussians |
| single image | TripoSplat (local) | object-centric generator, ≤262k gaussians |

The regression since the June runs is upstream of training: DA3 replaced
COLMAP. The 19 Sep bundle is the first calibrated COLMAP bundle on our
footage, and it has the far-field points back.

## What changed in the field

**SfM — the biggest practical change for us.**
- COLMAP 4.0 ships GLOMAP as a built-in *global* mapper. On the published
  benchmarks global mapping runs about 8x faster than incremental, at similar
  accuracy.
- COLMAP 4.1 adds Caspar, a GPU bundle adjuster reported as up to 100x faster
  than Ceres.
- COLMAP 4.2 keeps disconnected parts as separate models instead of dropping
  them (`GlobalMapper.multiple_models`), and adds LoMa learned matching via
  ONNX.
- Prebuilt binaries are Windows and macOS only, so our Linux worker would
  build from source.

Our 548-minute mapper is exactly the part these address.

**Training.**
- gsplat 1.5.x (latest tag 1.5.3) has MCMC densification with a fixed
  gaussian budget, a bilateral-grid appearance model, 3DGUT (distorted
  cameras) and antialiasing. 2026 main-branch work added a faster rasterizer
  and native MCMC noise.
- splatfacto still does not expose MCMC on our image. gsplat's own
  `simple_trainer.py` does.
- LichtFeld Studio (GPL-3, prebuilt Windows binary) packages MCMC + bilateral
  grid + 3DGUT in one trainer.
- The bilateral grid matters for iPhone footage, because auto-exposure
  changes between frames. That is a plausible contributor to our haze, which
  is otherwise explained by under-convergence.

**Floaters and sky.** No settled fix. The relevant ideas are:
- a separate background shell for distant content (two-stage foreground and
  background optimisation, arXiv 2510.09489)
- floater-suppression methods (StableGS)

Both are research code. Our cheapest lever remains a lower
`cull_alpha_thresh` plus more iterations per view.

**Feed-forward models.**
- VGGT-Ω (CVPR 2026), AnySplat, WorldMirror and DA3 all give poses, depth or
  splats in one pass.
- Long-sequence variants (Speed3R, Anchor3R, VGGT-Align, FFVO) target drift
  on long videos.
- They are great for drafts and short clips. They do not yet replace an
  optimised splat on 1600-frame outdoor captures, and they share DA3's
  weakness: monocular depth is least reliable far away, which is the
  scenery we lost.

**TripoSplat.**
- It generates one object from one image and makes up the unseen sides. It
  does not reconstruct a scene from many views, so it won't hold up on video.
- Where it could fit: props or objects inserted into a reconstructed scene,
  or a quick preview from a single still.

## Options for the 19 Sep bundle

| | change | rebuild? | est. cost | answers |
|---|---|---|---|---|
| **A** | splatfacto as-is on the COLMAP bundle, `cull_alpha_thresh` 0.005, ~40 it/view (≈64k iters) | no | ~$1.3 on l4x1 | Does COLMAP bring the scenery back once trained? Clean A/B against thorough3 |
| **B** | same bundle, gsplat 1.5.3 `simple_trainer` MCMC (cap ~3M) + bilateral grid + antialiased | worker image | ~$1–1.5 + build | Does the trainer fix the haze? |
| **C** | LichtFeld Studio locally on the RTX 3060 (12 GB), same bundle | no (Windows binary) | $0 | Same as B, free; may need images downscaled for VRAM; the PC also hosts the API |
| **D** | next capture: COLMAP 4.x global mapper + GPU BA in the worker | worker image | SfM hours → minutes (expected) | Makes COLMAP-for-SfM cheap enough to be the default |
| **E** | hybrid COLMAP poses + DA3 depth as dense seed (existing plan) | no | ZeroGPU free | Near-field density without losing the far field |

## Recommendation

1. **Run A first.** It needs no rebuild and is the experiment the 19 Sep
   handoff already set up. It also isolates the SfM change from any trainer
   change.
2. **Then B or C on the same bundle.** C first if a local trial is
   acceptable: it costs nothing and tells us whether MCMC plus the bilateral
   grid is worth rebuilding the image for.
3. **D for the next capture.** A worker image that combines COLMAP 4.x and
   gsplat 1.5.3 makes B and D one rebuild.
4. **Keep DA3 as the draft preset; don't build on TripoSplat for video.**

## Sources

- COLMAP 4.0 (GLOMAP integration): https://radiancefields.com/colmap-4.0-introduces-major-performance-and-infrastructure-updates
- COLMAP 4.1 (Caspar GPU BA): https://radiancefields.com/colmap-4.1.0-ships-caspar-gpu-bundle-adjustment-and-native-360-reconstruction
- COLMAP 4.2 (multi-component global mapping, LoMa): https://radiancefields.com/colmap-4.2.0-adds-multi-component-global-mapping-and-loma-learned-matching
- GLOMAP: https://www.emergentmind.com/topics/glomap
- gsplat: https://github.com/nerfstudio-project/gsplat/ · 1.5.3: https://radiancefields.com/gsplat-1-5-3-released-by-nerfstudio · MCMC in nerfstudio: https://radiancefields.com/nerfstudio-integrates-3dgs-mcmc · 3DGUT: https://radiancefields.com/nerfstudio-integrates-3dgut
- LichtFeld Studio: https://github.com/MrNeRF/LichtFeld-Studio · https://radiancefields.com/platforms/lichtfeld-studio
- Outdoor two-stage background shell: https://arxiv.org/pdf/2510.09489v1 · StableGS: https://arxiv.org/html/2503.18458v1 · SSA-3DGS: https://arxiv.org/abs/2607.05598
- VGGT-Ω: https://www.robots.ox.ac.uk/~vedaldi/research/2026/vggt-omega/vggt-omega.html · CVPR 2026 roundup: https://www.digitalsense.ai/blog/best-of-cvpr-2026 · FFVO: https://arxiv.org/pdf/2609.13733
- AnySplat: https://huggingface.co/papers/2505.23716 · WorldMirror: https://arxiv.org/pdf/2510.10726
