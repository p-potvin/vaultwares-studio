<!-- v1.1.0 -->
# Virtual museum: feasibility and plan (Mon, 28 Dec 2026)

Status: **proposal, waiting for michael.** Cloud research and planning only; no museum code exists yet.
The laptop session starts at [section 9](#9-phases-and-gates).

What michael asked for (28 Dec 2026):

> "What i'll need in addition to this is a "virtual museum", kind of like the splat viewer in vaultwares-studio
> except we'd create the museum or take a pre-existing gaussian, whatever gives us the best results, and have the
> users move around in first person and view all the 3D mesh objects created by first pipeline."

He also said the art is not committed yet, only the basic viewer is.

**Decided since (28 Dec 2026):** the museum is private, for a few invited people, and will never be commercial. Phone
and tablet support is important, so it is part of phase 1 and of every gate after it.

---

## 1. Short answer

**It is feasible, in a browser, on hardware we already have.** The parts that could have sunk it were tested in the
cloud session (section 3). What is still unknown is speed on real GPUs, how it behaves on a real phone, and which look
michael prefers. Those need the laptop, the PC, and a phone in hand.

**Recommendation: build the museum as a mesh, bake its lighting in Blender, and hang the art in it.** Use gaussians
where they are strong (a courtyard behind the windows, a decor piece, a whole "scanned" wing later), not for the walls
that carry the art. Four reasons:

1. **People walk right up to paintings.** Splat walls are fuzzy up close, and the fuzz covers anything hung on them.
2. **We control the light.** A splat has its lighting frozen in, so new objects look pasted in unless we fake a match.
3. **Scale, floors and collisions are exact** in a building we model. Our own captures are not metric
   (`docs/occupancy-free-space-20260917.md`).
4. **It is the lightest option for phones.** Baked light is just a texture, so a phone does little lighting work.

This is an engineering judgement, not a proven result about looks. So phase 2 is a bake-off: the same room and the
same art, as a mesh and as gaussians, and michael picks.

## 2. What we start from

| piece | today | use for the museum |
|---|---|---|
| `vaultwares_studio/webviewer/` | three.js r160 + GaussianSplats3D 0.4.7, orbit camera with WASD fly and right-drag look | Reuse the look and movement maths. Build the museum beside it and leave this viewer alone. |
| `gui/viewport.py` | Qt WebEngine page (PySide6 6.7.2) fed by a loopback server | Can host the museum. The server only maps `/job/*`, so it needs one more content root. |
| splat tools (`splat_io`, `splat_packed`, `gravity_align`) | read, pack and level gaussians | Works as is: Spark loaded a `.splat` written by `splat_packed`. |
| `camera_paths.py`, `walk_patterns.py` | smooth camera paths | Guided tours later. |
| the art pipeline | not committed | Section 7 is the contract it should aim for. |

GaussianSplats3D can take a three.js scene, but its last npm release was 25 Jan 2025 and it has no crop boxes, level of
detail or environment capture. The museum needs all three if any splat is involved.

## 3. What was tested in the cloud

A throwaway page (not committed) with a synthetic gaussian wall, mesh paintings and a mesh sculpture. It ran on software
rendering, so it says nothing about speed.

| question | result |
|---|---|
| Do meshes and splats hide each other correctly? | **Yes.** Sampled pixels had the exact expected colour both ways round (within 2/255 in Qt). |
| Does it run in the studio's Qt version? | **Yes.** A bare window on PySide6 6.7.2 (Chromium 118) with Spark 2.5.0 and three r188 matched current Chromium, except the very first sample, taken before the splats had drawn. Tested on Linux, not on Windows or inside the studio app. |
| Can splats light the mesh art? | **Yes.** A chrome ball reflected the splat room through Spark's `renderEnvMap`. |
| Can a visitor walk, slide along walls and be stopped by a plinth? | **Yes**, with `Octree` and `Capsule`, which ship with three.js. No physics engine needed. |
| Can a painting hang on a splat wall? | **Only with a fix**, see below. |
| Do glass cases work among splats? | **No, not fully.** Glass tints splats that stand in front of it, or vanishes against splats behind it, depending on draw order. No issue in a mesh room. |

The painting problem, with the wall's gaussians scattered by 10 mm (errors are colour differences out of 255; "visibly wrong" means more than 8):

| distance from wall | painting pixels visibly wrong | mean error | mean error after the fix |
|---|---|---|---|
| 1 cm | 100% | 121 | 0.17 |
| 2 cm | 66% | 32 | 0.01 |
| 4 cm | 0% | 0 | 0 |

With 20 mm of scatter, 76% of the painting is still wrong at 4 cm. The fix is an invisible Spark `SplatEdit` box
that removes splats from 6 cm behind the canvas to 25 cm in front, 4 cm wider than the canvas on each side. Cutting to the
exact canvas size instead still leaves up to 11% of the painting wrong at 2 cm.

**The margin needs a backing panel.** With a thin frame or none, the 4 cm margin shows as dark flecks around the canvas.
A flat wall-coloured panel behind the art, slightly larger than the cut so its edges sit inside the remaining splats,
hides them. In the 8 cm of wall around the canvas, 2.2 to 2.7% was visibly off without the panel. With it, 0% was off
seen straight on and at most 0.7% from 45 degrees ("off" is more than 20 here, because the wall itself varies). My test wall was one plain colour. A patterned or unevenly lit wall needs the panel textured from the wall.

The scatter values are my assumption. Measure a real trained wall before relying on them.

## 4. The building: three candidates

| | A. Mesh, baked light | B. The same mesh turned into a splat | C. A real or generated splat |
|---|---|---|---|
| how | Model or adapt a gallery in Blender, bake with Cycles, export GLB | Render room A from a few hundred known cameras, train a splat on the renders | Capture a real place with our pipeline, or generate one |
| looks best at | walls, frames, close-up viewing | soft light, glossy floors | photographic atmosphere |
| weak at | can look "game-like" if the bake is poor | wall fuzz up close, glass | the same, plus scale, holes, and people or art already in the scan |
| collisions and scale | exact | exact (reuse A) | must be built and calibrated |
| on phones | lightest: the lighting is only a texture | about 1 to 1.5 million splats at once (Spark's phone defaults) | the same, larger scans need level of detail |
| cost | $0 on the PC | about $1 per run on HF going by our past runs ($0.77 and $0.98), or $0 with a local trainer | a capture day and permission, or a paid service |
| role | **default** | bake-off challenger, cheap once A exists | optional extra wing |

**Notes on B.** Rendered views come with perfect camera poses, so there is no COLMAP step, which is where most of our
capture trouble has been. Tools for this now exist: SplatPilot (a Blender 5.3 extension with its own trainer, Windows,
GPL-3; I could not confirm the price), or our own route of writing a `transforms.json` and training as we do now.

**Notes on C.** Being private and non-commercial opens this up, so C can now join the bake-off without a capture day:
- **Ready-made scans to try first.** "Sunnyvale Heritage Park Museum" on SuperSplat is listed as CC BY 4.0 (about
  4 million splats, 55 MB). FUNES.WORLD lists temple halls and ruins under CC BY-NC 4.0 as `.sog` files, a format Spark
  can read. I saw both only as search summaries, so check the licence and download button on the page.
- **Generated rooms: World Labs' Atlas.** Marble and its API end on 8 Jan 2027 and Atlas replaces them. Free and Standard
  tier outputs are for non-commercial use, which now fits. Still to check: whether the free plan can export at all.
  Rights to those outputs reportedly stay with World Labs and uploads may be used for training, so upload no personal
  photos.
- **HY-World 2.0 is open-weight but heavy**: an 80B panorama model and a 17B expansion model, and I found no published
  memory figures. Its licence excludes the EU, UK and South Korea.
- **Meshes to adapt for candidate A:** a CC BY 4.0 "Museum Gallery Halls" GLB and a CC BY light-baked gallery on
  Sketchfab (about 284k triangles). Check both listings at the source too.

None of this changes the recommendation. The problem with splat walls is how they look up close, not their licence.

## 5. The engine

**three.js with Spark, on WebGL2.** Same family as the current viewer, runs in Qt and in any browser, MIT licensed.

| option | why not first |
|---|---|
| three.js native `GaussianSplat` (r186+) | Needs `WebGPURenderer`, no streaming or level of detail yet. Likely the long-term home, so keep the splat code behind one small module. |
| PlayCanvas | Strongest splat tooling (walk mode, collision generation, relighting). It would mean a second engine beside the studio's. **This is the fallback** if Spark stalls. Its free `splat-transform` CLI is useful either way. |
| Unreal 5 | Best ceiling for image quality. But a phone or tablet would only get a video stream from the PC, normally one running copy per visitor, and it can't live in the studio window. If the browser look disappoints on the PC, the same GLB files could be tried there. |

**Spark's ownership is a risk to watch.** World Labs was bought by AMD this autumn. Spark is still active (2.5.0 came out on
25 Dec 2026) and MIT licensed, so we vendor a pinned copy.

**Phones are covered by the same page.** Spark lowers its own splat count on them (1 million on Android, 1.5 million on
iOS), and three's `KTX2Loader` handles both phone texture formats (ASTC and ETC2). Read in the source, not run on a phone.

**Pin the versions.** Spark 2.5.0 was tested here with three r180 (what Spark is developed against) and r188. Vendor
three's `addons/` folder too: Spark imports from it and fails to load without it. three.js removed several WebGL
features in r188, so upgrade on purpose, never automatically.

## 6. How it fits together

```text
art pipeline ──> artwork.glb + artwork.json ──┐
Blender ──────> building.glb + lightmaps ─────┼──> museum.json ──> webmuseum/ (browser page)
splats (optional) ──> .spz / .sog ────────────┘                      ├── phone, tablet, laptop: a browser page
                                                                     └── PC: the same, or inside the studio window
```

- **Code:** `vaultwares_studio/webmuseum/`, next to `webviewer/`, with its own vendored libraries. It is a static page,
  so it can move to its own repo later without a rewrite.
- **Content:** outside git. This repo is public, and models are large. Keep it in a content folder on the PC, off C:.
- **`museum.json`** is the single source of truth: rooms, doors, hanging slots, and which artwork sits in which slot.
  Moving a painting is a text edit, not a Blender job.

```json
{
  "version": 1,
  "units": "m",
  "spawn": { "room": "hall-1", "position": [0, 0, 6], "yaw": 180 },
  "rooms": [{
    "id": "hall-1",
    "building": "rooms/hall-1.glb",
    "collider": "rooms/hall-1.collider.glb",
    "neighbours": ["hall-2"],
    "slots": [
      { "id": "north-1", "kind": "wall", "position": [-2, 1.5, -5], "yaw": 0, "max": [2.0, 1.6] },
      { "id": "centre", "kind": "plinth", "position": [0, 0.9, 0], "yaw": 0, "max": [0.8, 1.5, 0.8] }
    ]
  }],
  "placements": [{ "slot": "north-1", "artwork": "stand-in-001" }]
}
```

- **Who can open it:** the PC serves the page to devices on the home network, or on the tailnet when away from home.
  Nothing is exposed to the internet. The PC has to be on. The studio's current server only answers the PC itself, so
  this is a new, separate step that needs michael's OK.

**Page modules:** `world` (loads rooms and neighbours, drops the rest), `walk` (collision and movement, with separate
mouse and touch input), `quality` (picks the phone, laptop or PC budget and lowers it if frames drop), `artwork`
(loading, detail levels, spotlight), `inspect` (close-up view and label), `splats` (the only file that touches Spark).

## 7. What the art pipeline should deliver

This is the part michael can use now, while that pipeline is still being built.

**One folder per artwork: `artwork.glb` and `artwork.json`.**

| rule | paintings | sculptures and objects |
|---|---|---|
| size | real size in metres, +Y up | same |
| origin | centre of the **back**, facing +Z | centre of the **bottom** |
| shape | flat canvas, frame as a separate mesh, brush relief in a normal map | closed mesh, no floating bits |
| detail levels (triangles) | not needed | about 300k / 60k / 10k |
| textures | colour up to 4096 px, plus normal | colour, normal, roughness/metal: 4096 px for hero pieces, else 2048 |

- **No baked shadows or highlights in the colour texture.** This is the rule most likely to be broken, because
  image-to-3D tools often paint the source photo's lighting into the colour. It will clash with the museum's lights.
- **Compress for the GPU, not just the disk**: KTX2 textures and meshopt geometry (`gltf-transform`). A 4096 px map
  takes about 22 MB of video memory in KTX2's 8-bit formats, against about 89 MB uncompressed.
- **Phones add no work here.** Deliver full size. The museum's import step makes the 2048 and 1024 px copies.

```json
{
  "id": "stand-in-001",
  "kind": "painting",
  "title": { "en": "…", "qc": "…" },
  "artist": "…", "year": "…", "medium": { "en": "…", "qc": "…" },
  "size_m": { "w": 0, "h": 0, "d": 0 },
  "source_url": "…", "licence": "CC0"
}
```

`size_m` is in metres, like the GLB and `museum.json`, so nothing needs converting. The label on screen can show centimetres.

Fill in `source_url` and `licence` even though the museum is private. It costs nothing now and is hard to rebuild later.

## 8. How it should feel

- **Moving:** WASD or arrows, mouse look after a click, Shift to walk faster. Eye height 1.6 m, walking speed 1.4 m/s,
  no jumping. Keep right-drag look as well: the current viewer dropped pointer lock because it hid the cursor. In Qt,
  mouse lock needs a permission handler (`featurePermissionRequested`, present in 6.7.2) and must start from a click.
- **Moving on a phone or tablet:** tap the floor to walk there, drag to look around. For free movement, press and
  hold on the left side and a thumb stick appears there. Tapping only reaches what you can see, so a straight walk with wall
  sliding is enough and no route finding is needed. Works in portrait and landscape.
- **Looking closely:** walk up and press E, or click or tap the artwork. The camera glides to a good distance, paintings
  zoom and sculptures turn (pinch and drag on touch). Esc or a close button returns to the same spot.
- **iPhone and iPad limits:** Safari there has no mouse lock, and only partial support for full screen. Nothing may depend on
  either. Adding the page to the home screen is the way to lose the browser bars.
- **Hanging:** picture centres at 150 cm. Museums commonly use 57 to 60 inches (145 to 152 cm).
- **Lighting:** baked light on the building, one captured environment map per room for reflections, and a fixed pool of
  4 to 6 real spotlights shared by the nearest artworks. When a spotlight changes artwork it fades out, moves, redraws its
  shadow once (`light.shadow.needsUpdate = true`, with `light.shadow.autoUpdate = false`) and fades back in. Do not
  switch lights on and off with `visible`: three.js compiles new shaders for each new number of lights, which can
  stutter. Do not use the renderer-wide "draw shadows once" switch at room load either: a light that was off at that
  moment gets no shadow later. Checked on three r188. Phones start with 2 spotlights and no live shadows.
- **Words:** every label and button in EN and QC, using `vaultwares-themes` tokens.
- **Scope:** one visitor at a time in their own copy. Seeing other visitors is a separate project.

**Starting budgets** (my targets, to be corrected by phase 1 measurements):

| | PC | laptop | phone and tablet |
|---|---|---|---|
| frame rate | 60 fps at 1080p | 30 fps or better at 1080p | steady 30 fps |
| sharpness | full | full | pixel ratio capped at 2, lowered if frames drop |
| triangles in view | 3 million | 1 million | 500,000 |
| texture memory | 1.5 GB | 700 MB | 120 MB |
| splats, if any | 2.5 million | 1 million | 1 million |
| first room download | 60 MB | 60 MB | 25 MB |

**Memory is the hard limit on iPhones.** Safari reloads a page that uses too much. Apple publishes no figure. Developers
report trouble from roughly 300 to 500 MB for the whole page, sometimes less, and advise about 100 MB of textures. So:

- **Load by room, by size.** With three maps each, one work takes about 67 MB at 4096 px, 17 MB at 2048 px and 4 MB at
  1024 px. Forty works would need 2.7 GB, 0.7 GB or 0.17 GB. PC and laptop use 2048 px, phones 1024 px, and only the
  piece being inspected goes one size up.
- **Phones keep one room loaded**, plus the next one only when someone walks towards its door.
- **Survive a reload.** Save the visitor's room and position, and return them there if Safari restarts the page.
- **Do not copy the current viewer's pixel ratio.** GaussianSplats3D uses the full
  `devicePixelRatio` by default, and `viewer.js` keeps that. At a ratio of 3, it draws 2.25 times the pixels of a cap at 2.

## 9. Phases and gates

Each phase ends with something michael can walk through. Do not start one until the previous gate is met.

**Phase 0: bench check** (laptop, then PC)
1. Confirm the laptop can SSH to the PC. The host inventory lists RDP for that machine, not SSH.
2. Check for Blender on the PC (5.3 or later if we try SplatPilot) and pick the content folder.
3. Collect six CC0 stand-ins: three sculptures (Smithsonian 3D, or The Met's 2026 3D models, checking each page for
   CC0) and three Met Open Access paintings.
4. List the phones and tablets that will be used. The oldest one sets the phone budget.
5. With michael's OK, serve a test page from the PC to one phone and one tablet.
- **Gate:** a three.js page reports the real GPU name, not SwiftShader or WARP, on both machines, and opens on the phone
  and the tablet. Browsers may hide the exact name there, so opening and drawing is enough.

**Phase 1: grey-box museum**
1. Two plain rooms and a doorway from `museum.json`, with collisions and first-person movement.
2. Touch controls and the phone budget, built together with mouse and keyboard, not after.
3. The six stand-ins, with labels and close-up view.
4. The same page inside the studio viewport on Windows.
- **Gate:** michael can walk it on the PC, the laptop, a phone and a tablet. Nothing falls through a floor, the budget
  table is filled in with measured numbers, and the phone runs for ten minutes without reloading the page.

**Phase 2: the look bake-off**
1. Room 1 as candidate A: modelled, lit and baked.
2. The same room as candidate B, using A's collider and slots.
3. Candidate C: one of the ready-made scans from section 4.
4. Compare from identical cameras: across the room, at 2 m, and at 50 cm from a painting. Check that splat and mesh
   colours match under the chosen tone mapping.
5. Repeat on the phone. A phone screen hides wall fuzz but not a low frame rate.
- **Gate:** michael picks. If B wins on atmosphere but fails at 50 cm, use mesh walls with splat decor. If B wins on the PC
  but is too slow on phones, phones get A: both share the same collider and slots.

**Phase 3: the real museum**
1. The full floor plan, with rooms loading as you approach.
2. Real art through the section 7 contract, with a validator that rejects bad files and says why.
3. Automatic hanging: fill slots by size, with manual overrides in `museum.json`.
- **Gate:** ten real artworks placed without touching Blender or code, and the whole museum walked on a phone.

**Phase 4: extras, in michael's order.** Guided tour, placement editor, audio guide, headset support.

**Phase 5: inviting people.** Give each person's device access over the home network or the tailnet, and show them how to
add the museum to their home screen. There is no public version, so no hosting and no public build.

### Notes for the laptop session

- **Where the page runs decides which GPU is tested.** The laptop's browser opening a page served by the PC tests the
  *laptop's* GPU. To test the PC's, the browser has to run on the PC.
- **A browser started over SSH on Windows may not get the GPU.** I found no reliable answer either way. Read the
  renderer name first (`viewer.js` already logs it). If it is a software one, start it in the desktop session instead.
- **Phones cannot be judged by emulation.** Browser phone mode checks the layout and the touch logic, not speed or memory.
- **Debugging a phone:** Android shows its console on the laptop over USB. An iPhone needs a Mac for that, so give the
  page its own overlay with frame rate, texture memory and the last error.
- **The PC's main GPU is shared** with the enrichment gateway, ComfyUI and Unreal. Check it is free before a bake.
- **Do not install a second CUDA torch there** (house rule). Candidate B needs a trainer with its own binary, or HF Jobs.
- **HF Jobs cost money**, so each run needs michael's OK, as the studio already enforces.

## 10. Risks

| risk | how likely | what we do |
|---|---|---|
| The art arrives with lighting baked into its colours | high | Contract rule, checked by the validator. Test one real piece as early as phase 1. |
| The mesh museum looks sterile | medium | That is what the bake-off is for. Good light and materials matter more than triangle count. |
| An iPhone runs out of memory and reloads the page | medium to high | 1024 px textures, one room at a time, position saved. Tested from phase 1. |
| Too much texture memory on the laptop | medium | Room-by-room loading, 2048 px by default. |
| Touch movement feels clumsy | medium | Tap to walk as the simple default. Let someone who doesn't play games try it in phase 1. |
| Generated sculptures have invented or melted backs | medium | Place them against walls, or keep them out of the centre slots. |
| Spark stalls under its new owner | low to medium | Pinned copy, one module to replace, PlayCanvas or native three.js as the fallback. |
| Qt on Windows behaves differently from the Linux test | low | Phase 1 checks it. The plain browser version does not depend on Qt. |

**On rights, briefly (not legal advice).** A private, non-commercial museum can use assets under non-commercial licences.
Those licences still ask for credit, and research-only datasets such as InteriorGS stay out. This repo is public, so no
art, scans or building files go into it.

## 11. Questions for michael

**Answered on 28 Dec 2026:** who visits (private, a few invited people, never commercial) and which devices matter
(phones and tablets are important, alongside the PC and laptop).

Four are left. Work can start on the defaults.

1. **What style of museum?** Default: a bright modern gallery with a skylight. The alternative is a classical hall with
   mouldings and coloured walls, which needs more modelling.
2. **Which phones and tablets, and will they be used away from home?** Default: an iPhone and an iPad up to about five
   years old and a mid-range Android phone, at home first and over the tailnet when away.
3. **Which art comes first, and roughly how many pieces?** Default: about 40 works over 4 to 6 rooms.
4. **Same repo or a new one?** Default: here, in `vaultwares_studio/webmuseum/`, until it proves itself.

## 12. Sources

Read directly: the npm packages `@sparkjsdev/spark` 2.5.0 and `three` r180 and r188 (source and types), the
[Spark releases](https://github.com/sparkjsdev/spark/releases), the
[three.js migration guide](https://github.com/mrdoob/three.js/wiki/Migration-Guide), and the
[HY-World 2.0 repo and licence](https://github.com/Tencent-Hunyuan/HY-World-2.0).

Seen only through search summaries, because the cloud session's network blocks these sites. Re-check before relying on
a detail:

- Marble shutdown: [World Labs docs](https://docs.worldlabs.ai/discontinuation) ·
  output rights: [World Labs terms](https://docs.worldlabs.ai/terms-of-service),
  [Atlas terms](https://docs.atlas.worldlabs.ai/terms-of-service) (not read, start there) ·
  AMD deal: [VLSI Korea](https://www.vlsi.kr/en/amd-world-labs-acquisition-closes-en/)
- Native three.js splats: [Radiance Fields on r186](https://radiancefields.com/three.js-ships-its-native-gaussian-splat-renderer-and-splat-raycasting-in-r186)
- PlayCanvas: [walk mode](https://blog.playcanvas.com/new-in-supersplat-walk-mode-streamed-lod-and-easy-upload/) ·
  [relighting](https://developer.playcanvas.com/user-manual/gaussian-splatting/building/relighting/) ·
  [splat-transform](https://github.com/playcanvas/splat-transform)
- Blender to splat: [SplatPilot overview](https://digitalproduction.com/2026/11/23/splatpilot-blender-gaussian-splats/) ·
  [product page](https://superhivemarket.com/products/splatpilot)
- Plain indoor walls are hard for splats: [TIDI-GS](https://arxiv.org/abs/2601.09291v2) ·
  [PlanarGS](https://arxiv.org/abs/2510.23930v1)
- Unreal streaming: [Epic's overview](https://dev.epicgames.com/documentation/unreal-engine/overview-of-pixel-streaming-in-unreal-engine?lang=en-US)
- Stand-in art: [The Met's 3D models](https://www.metmuseum.org/press-releases/3-d-models-announcement-2026) ·
  [Smithsonian Open Access](https://www.si.edu/openaccess/faq)
- Gallery meshes: [Museum Gallery Halls](https://vinish.dev/free-3d-models/work-interior-scenes/museum-gallery-halls) ·
  [Art Gallery on Sketchfab](https://sketchfab.com/3d-models/art-gallery-3c3248e07296402ead6facab0a09bdcc)
- Ready-made scans: [Sunnyvale Heritage Park Museum](https://superspl.at/scene/d5d397aa) ·
  [FUNES.WORLD datasets](https://funes.world/datasets) · [InteriorGS](https://huggingface.co/datasets/spatialverse/InteriorGS)
- Phones: [mouse lock](https://caniuse.com/pointerlock) and [full screen](https://caniuse.com/fullscreen) support ·
  [Spark's level of detail defaults](https://sparkjs.dev/docs/lod-getting-started/) (also read in the source) ·
  iPhone memory, developer reports only: [three.js mobile guide](https://threejsresources.com/guides/mobile-performance),
  [WebGL memory on mobile](https://blog.solaya.ai/blog/webgl-memory-limits-mobile),
  [WebKit bug 300782](https://bugs.webkit.org/show_bug.cgi?id=300782)
- Hanging height: [Everson Museum](https://bulletin.everson.org/?p=164) ·
  [Fine Art Shippers](https://fineartshippers.com/museum-standard-art-hanging-best-practices-and-guidelines-to-follow/)
