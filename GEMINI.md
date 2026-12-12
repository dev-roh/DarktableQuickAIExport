# Darkroom AI (`DarktableQuickAIExport`) — Permanent Project Rules & Architecture (`GEMINI.md`)

This repository (`https://github.com/dev-roh/DarktableQuickAIExport`, checked out locally at `C:\Tools\darkroom-ai`) is a reusable, two-stage AI-assisted Python CLI + Streamlit photo-shoot darkroom pipeline invoked globally from any `.ARW` / RAW folder via `/darkroom`. Future sessions modifying or extending this repo MUST follow every rule below unless explicitly overridden.

---

## 1. Repository & Directory Contract

- **Application root:** Holds all Python modules, `GEMINI.md`, `requirements.txt`, `README.md`, and `.venv/`.
- **Global Slash Command:** `~/.gemini/antigravity/skills/darkroom/SKILL.md` (`name: darkroom`, `disable-model-invocation: true`) enables running `/darkroom` inside `agy` from any shoot directory.
- **Target shoot root (`<TARGET_DIR>`):** Passed at runtime (e.g., `cli.py --stage triage .` or `cli.py "D:\Photos\Debrigarh_RAW"`). Never hardcode shoot-specific paths into the codebase.
- **Non-destructive RAW guarantee:** Source RAW files (`*.ARW`, `*.CR3`, `*.NEF`, `*.DNG`, `*.RAF`, `*.ORF`, `*.RW2`) inside `<TARGET_DIR>` are **read-only**. Never rename, move, overwrite, or delete source RAW files.
- **Working directory (`<TARGET_DIR>\.darkroom_work\`):**
  - `triage_manifest.json` — per-frame EXIF, subject-ROI acutance, 1–10 rating, burst rank, category, bounding box, and export state.
  - `thumbs/` — cached lightweight JPEG thumbnails (`<= 1024px`) extracted from embedded EXIF previews.
  - `grids/` — labeled 3x3 contact-sheet grids (`grid_*.jpg`, max `1536px` wide, `512px` per tile) containing Top-3 burst winners for Stage B AI vision inspection.
  - `ai_decisions.json` — Stage B AI vision output (verified category, normalized `[x1, y1, x2, y2]` subject bounding box, crop preset, exposure/highlight/shadow/denoise/mask parameters).
  - `xmp/` — generated Darktable `.xmp` sidecar files (`<stem>.xmp`).
  - `previews/` — 1280px review previews rendered by `--stage render`.
  - `dt_config_w0/`, `dt_config_w1/` — isolated Darktable `--configdir` folders (one per worker).
  - `blender/` — optional Blender VSE scripts, GPS route-map cards, and `.blend` files.
- **Exports directory (`<TARGET_DIR>\exports\`):**
  - `<TARGET_DIR>\exports\<category>\<stem>.jpg` — final sRGB JPEGs organized by category (supports nested categories such as `exports\landscapes\jungle\`).
  - `<TARGET_DIR>\exports\video\` — optional Blender VSE MP4 renders.

---

## 2. Two-Stage `/darkroom` Workflow

1. **Stage A — Local Python Fast Triage (`cli.py --stage triage .`, 0 tokens):**
   - Streams one embedded EXIF thumbnail at a time in memory (never decodes full 26 MP RAW buffers).
   - Evaluates **subject-ROI acutance** (center-biased Sobel saliency mask so shallow-DOF bokeh backgrounds are not penalized).
   - Filters out empty frames, frames below `min_sharpness` (`45.0` default), and frames below the **70% burst-relative acutance cutoff** (`0.70 * max_burst_sharpness`).
   - Clusters sequential shots into bursts (`<= 2.5s`), computes `1–10` ratings (`rating_1_10`), and retains **Top 3** per burst/scene.
   - Stitches all Top-3 candidates into labeled **3x3 contact-sheet grids** (max `1536px` wide, `512px` per tile) in `.\.darkroom_work\grids\`.
2. **Stage B — AI Vision Inspection & Precision XMP Render (`ai_decisions.json` + `cli.py --stage render .`):**
   - `agy` visually inspects `.\.darkroom_work\grids\grid_*.jpg` (respecting optional user instructions like `/darkroom focus on birds, keep moodier`).
   - Writes `.\.darkroom_work\ai_decisions.json` per Top-3 candidate with:
     - Exact category from the standard taxonomy (`Section 4`).
     - Normalized `[x1, y1, x2, y2]` subject bounding box for birds/animals/insects/subjects.
     - Tailored `exposure_ev`, `highlight_recovery`, `shadow_lift`, `vibrance`, `denoise_level`, `sharpen_amount`, `crop_preset`, and feathered mask parameters.
   - `cli.py --stage render .` merges `ai_decisions.json`, writes `.xmp` sidecars, renders `1280px` review previews via `darktable-cli` (max 2 workers), and launches the Streamlit review/export dashboard.
3. **Final Export (`cli.py --stage export .` or Streamlit button):**
   - Exports final sRGB 8-bit JPEGs (`quality=95`, default `2048px` max edge) into `.\exports\<category>\<stem>.jpg`.

---

## 3. Module Map (Keep Edits Local)

| File | Responsibility |
| :--- | :--- |
| `cli.py` | Argparse CLI entrypoint (`--stage triage|render|export` plus `run`, `triage`, `classify`, `export`, `video`, `ui`). |
| `triage.py` | Streaming EXIF/thumbnail extraction, subject-ROI acutance, 70% burst-relative cutoff, 1–10 ratings, Top-3 culling, and 3x3 512px grid stitching. |
| `classifier.py` | 11-category taxonomy, EXIF/color heuristic fallback, `ai_decisions.json` validation & merging, and UI override persistence. |
| `xmp_builder.py` | Darktable 5.6+ XMP generator: `lens` correction, `highlights`, `exposure`, `filmicrgb`, `colorbalancergb`, `diffuse`, `bilat`, subject-locked `vignette` mask, and subject-centered `crop`. |
| `dt_runner.py` | Bounded 2-worker `darktable-cli` runner (`render_previews` and `export_shoot`) with isolated `--configdir`s and `--library :memory:`. |
| `app.py` | Streamlit review & override dashboard (previews, 3x3 grids, AI decision inspection, per-frame sliders, final export). |
| `blender_vse.py` | Optional Blender headless VSE script & GPS route-map card generator. |

---

## 4. Categories

Standard shoot categories (extensible in `classifier.py`):
1. `birds`
2. `animals`
3. `insects`
4. `reptiles_amphibians`
5. `flora_flowers`
6. `people`
7. `landscapes/jungle`
8. `landscapes/sunset_sunrise`
9. `landscapes/waters`
10. `landscapes/hills_scenic`
11. `moon_astrophotography`
- Fallbacks / non-export states: `general`, `needs_review`, `Rejected_Blur`, `Rejected_Empty`, `Culled_Burst`, `Rejected_AI`.

---

## 5. Darktable Lens / Mask / Crop & JPEG Export Rules

- **Lens Correction (`lens`):** Automatically enabled when EXIF `lens_model` is present (distortion, TCA, vignetting).
- **Subject-Locked Crop & Feathered Mask:** `subject_bbox` (`[x1, y1, x2, y2]`) centers both `crop` aspect framing and the feathered `vignette` peripheral mask onto the exact AI-detected subject rather than foreground branches.
- **JPEG Export Specs:** `--icc-type SRGB`, `--out-ext jpg`, `--hq 1`, `--upscale 0`, `--apply-custom-presets 0`, JPEG quality `95` in isolated worker `darktablerc`, default max long edge `2048px` (`1280px` for `--stage render` previews).

---

## 6. Hardware & Token Constraints (16 GB RAM / RTX 3060 6 GB VRAM)

1. **Streaming Thumbnail Extraction:** Never call `raw.postprocess()` during triage. Open one RAW file at a time, extract embedded preview bytes, and periodically `gc.collect()`.
2. **Parallel Worker Cap:** `darktable-cli` MUST run with `max_workers <= 2`, isolated `--configdir`s, and `--library :memory:`.
3. **3x3 Contact-Sheet Grids:** Inspect Top-3 candidates in 3x3 grids (max `1536px` wide, `512px` per tile) rather than sending full-res individual images to LLM vision.
