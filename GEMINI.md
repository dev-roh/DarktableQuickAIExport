# Darkroom AI — Permanent Project Rules & Architecture (`GEMINI.md`)

This repository (`C:\Tools\darkroom-ai`) is a reusable, modular Python CLI + Streamlit photo-shoot darkroom pipeline. Future sessions modifying or extending this repo MUST follow every rule below unless the user explicitly overrides one.

---

## 1. Repository & Directory Contract

- **Application root:** `C:\Tools\darkroom-ai` holds all Python modules, `GEMINI.md`, `requirements.txt`, `README.md`, and the `.venv/` virtual environment.
- **Target shoot root (`<TARGET_DIR>`):** Passed at runtime (e.g., `python cli.py "D:\Photos\Debrigarh_RAW"`). Never hardcode shoot-specific paths into the codebase.
- **Non-destructive RAW guarantee:** Source RAW files (`*.ARW`, `*.CR3`, `*.NEF`, `*.DNG`, `*.RAF`, `*.ORF`, `*.RW2`) inside `<TARGET_DIR>` are **read-only**. Never rename, move, overwrite, or delete source RAW files.
- **Working directory (`<TARGET_DIR>\.darkroom_work\`):**
  - `triage_manifest.json` — full per-frame metadata, blur/exposure metrics, burst ranks, categories, XMP overrides, and export status.
  - `thumbs/` — cached lightweight JPEG thumbnails (`<= 1024px`) extracted from embedded EXIF previews.
  - `contact_sheets/` — labeled 512px-cell grid images (`contact_sheet_*.jpg`) for low-token LLM vision or manual review.
  - `xmp/` — generated Darktable `.xmp` sidecar files (`<stem>.xmp`), kept out of the RAW folder unless explicitly requested.
  - `dt_config_w0/`, `dt_config_w1/` — isolated Darktable `--configdir` folders (one per worker).
  - `blender/` — generated Blender VSE scripts, route-map assets, and temporary `.blend` files.
- **Exports directory (`<TARGET_DIR>\exports\`):**
  - `<TARGET_DIR>\exports\<Category>\<stem>.jpg` — final sRGB JPEGs organized by category.
  - `<TARGET_DIR>\exports\video\` — optional Blender VSE MP4 renders.

---

## 2. Module Map (Keep Edits Local)

| File | Responsibility |
| :--- | :--- |
| `cli.py` | Argparse CLI entrypoint (`run`, `triage`, `classify`, `export`, `video`, `ui`) and directory bootstrapping. |
| `triage.py` | Streaming one-at-a-time embedded EXIF thumbnail extraction, EXIF parsing, subject-isolated blur scoring, Top-3 burst culling, and 512px contact-sheet generation. |
| `classifier.py` | Category definitions, EXIF/visual heuristic pre-classification, confidence scoring, `Needs_Review` flagging, and contact-sheet label ingestion. |
| `xmp_builder.py` | Darktable XMP sidecar generator: lens correction, tone/color baseline, ISO-aware denoise, subject/background masking, and crop/aspect-ratio rules. |
| `dt_runner.py` | Subprocess runner for `darktable-cli` capped at `max_workers=2` with isolated `--configdir`s and `--library :memory:`. |
| `app.py` | Streamlit review & override UI (filter by category/burst/rejected, inspect thumbnails & contact sheets, adjust crop/exposure/category, trigger export/video). |
| `blender_vse.py` | Optional Blender headless VSE script generator & runner for map/route cards + slideshow video assembly. |

---

## 3. Categories

Standard shoot categories (extensible in `classifier.py`):
1. `Birds` — Avian subjects (typically telephoto >= 200mm, fast shutter).
2. `Mammals_Wildlife` — Terrestrial wildlife / safari subjects.
3. `Landscape_Habitat` — Wide/medium focal lengths (<= 70mm), scenic vistas, habitats.
4. `Macro_Detail` — Close-up flora, insects, textures.
5. `People_Field` — Portraits, field team, camp/documentary shots.
6. `General` — Keepable frames not fitting a specialized bucket.
7. `Needs_Review` — Low-confidence / ambiguous shots routed to labeled 512px contact sheets for LLM vision or human review.
8. Non-export triage states: `Rejected_Blur` (failed subject sharpness) and `Culled_Burst` (outside Top-3 in a burst).

---

## 4. Subject-Isolated Blur Filtering Rules

- **Core Principle:** Shallow depth-of-field shots (sharp wildlife/bird subject against creamy bokeh background) MUST NOT be penalized for blurred backgrounds.
- **Algorithm (`triage.py`):**
  1. Extract only the embedded EXIF thumbnail in memory (never decode the 26 MP RAW buffer).
  2. Build a **subject region mask** combining:
     - A soft center-biased spatial prior (central ~60% of frame).
     - High-gradient saliency detection (Sobel gradient magnitude thresholded to isolate crisp in-focus subject edges/textures from smooth bokeh).
  3. Compute Laplacian variance and Tenengrad energy **only within the subject mask** (`subject_sharpness`), plus highlight/shadow clipping percentages.
  4. Frames with `subject_sharpness < min_subject_sharpness` (default configurable in CLI/UI) are marked `Rejected_Blur` unless manually overridden.

---

## 5. Top-3 Burst Culling Rules

- **Burst Grouping:** Sort valid frames chronologically by EXIF `DateTimeOriginal` (fallback: file modified time). Group consecutive frames into a burst when `delta_seconds <= burst_gap_seconds` (default `2.5s`) and focal length / camera body match.
- **Ranking:** Score each frame in a burst by `subject_sharpness` with penalties for severe highlight clipping (`> 8%`) or crushed shadows (`> 25%`).
- **Selection:** Keep **Top 3** (`top_n = 3`) sharpest frames per burst (`keep = True`, `burst_rank = 1..3`). Mark remaining burst frames as `Culled_Burst` (`keep = False`).
- **Safety Rule:** Every non-blurry singleton (burst size 1) is always kept (`burst_rank = 1`).

---

## 6. Darktable Lens / Mask / Crop XMP Rules

All XMPs are generated programmatically by `xmp_builder.py` into `<TARGET_DIR>\.darkroom_work\xmp\` and passed explicitly to `darktable-cli`:
- **Lens Correction (`lens`):** Enabled automatically when EXIF lens metadata is available (distortion, TCA, vignetting correction).
- **Baseline Tone & Color Stack:**
  - `highlights`: Highlight reconstruction enabled.
  - `exposure`: Configurable EV offset (`exposure_ev`, default `+0.25` for conservative RAW exposure headroom, adjustable per image in manifest/UI).
  - `filmicrgb`: Tone curve mapping RAW dynamic range cleanly without clipped highlights.
  - `colorbalancergb`: Subtle natural vibrance/saturation boost (`+8%` to `+12%` depending on category).
  - `denoiseprofile`: ISO-scaled denoising (stronger above ISO 1600).
  - `sharpen`: Category-tuned output sharpening (crisper for `Birds` / `Mammals_Wildlife`, gentler for `People_Field`).
- **Subject / Background Masking:**
  - Optional subject-pop radial/vignette mask (`vignette` / masked exposure separation) enabled by default for wildlife/bird/macro categories to gently darken peripheral distractors (`-0.25` to `-0.4` EV periphery) and draw focus to the subject without halos.
- **Crop & Aspect Ratio Rules:**
  - Supports presets: `original`, `3:2`, `16:9`, `4:5`, `1:1` (applied via `crop` module normalized bounds `[left, top, right, bottom]`).
  - Optional subject-centered smart crop computed from the saliency bounding box when `auto_crop` is enabled, always respecting minimum margin padding.

---

## 7. JPEG Export Specs

Executed via `darktable-cli` in `dt_runner.py`:
- **Color Profile:** `--icc-type SRGB`
- **Format & Bit Depth:** 8-bit JPEG (`--out-ext jpg`), JPEG quality `95` (configured inside isolated worker `darktablerc`).
- **Resolution:** Default max long edge `2048px` (`--width 2048 --height 2048 --upscale 0 --hq 1`), configurable to `0` for full-resolution archive export.
- **Output Path:** `<TARGET_DIR>\exports\<Category>\<stem>.jpg`.
- **Metadata:** Preserved from source RAW EXIF.

---

## 8. Hardware & Low-Token Constraints (16 GB RAM / RTX 3060 6 GB VRAM)

1. **Streaming Thumbnail Extraction:** Open one RAW file at a time (`with rawpy.imread(path)`), extract embedded EXIF preview bytes (`extract_thumb()` with `exifread` fallback), close immediately, and call `gc.collect()` periodically. **Never** call `raw.postprocess()` on full 26 MP RAW buffers during triage or classification.
2. **Parallel Worker Cap:** `darktable-cli` MUST run with at most **2 parallel workers** (`max_workers <= 2`). Each worker MUST receive an isolated `--configdir` (`dt_config_w0`, `dt_config_w1`) and `--library :memory:` so SQLite locks never collide and OpenCL allocations stay safely within 6 GB VRAM.
3. **Contact-Sheet LLM Vision Review:** When shots are flagged `Needs_Review` (or requested for AI classification), generate labeled contact-sheet grids (`<= 512px` per cell, 4x4 or 5x4 grid) in `<TARGET_DIR>\.darkroom_work\contact_sheets\` rather than sending individual images.

---

## 9. Optional Blender Map / VSE Video Rules

- Handled exclusively in `blender_vse.py`.
- Triggered only on explicit user request (`cli.py video` or Streamlit UI button).
- Uses exported JPEGs (`<TARGET_DIR>\exports\`) plus EXIF timestamps/GPS coordinates from `triage_manifest.json`.
- Generates a self-contained Blender Python script in `<TARGET_DIR>\.darkroom_work\blender\build_vse_story.py` and optionally runs `blender --background --python ...` to render a `1920x1080` (or `3840x2160`) 30fps H.264 MP4 (`FFMPEG`) with:
  - Optional GPS route-map intro/overlay card if GPS EXIF tags exist (or shoot title card if absent).
  - Chronological image strips in Blender's VSE (`SequenceEditor`) with smooth crossfades and subtle Ken Burns scale/pan keyframes.
- Output saved to `<TARGET_DIR>\exports\video\shoot_recap.mp4`.
