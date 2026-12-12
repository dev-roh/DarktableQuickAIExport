# DarktableQuickAIExport (Darkroom AI)

Reusable, two-stage AI-assisted Python CLI + Streamlit + Darktable pipeline for RAW photo shoots, executable from **any** RAW folder via the global Antigravity slash command `/darkroom`.

Optimized for 16 GB RAM, RTX 3060 (6 GB VRAM), and low token usage:
- **Stage A (`--stage triage`, 0 tokens):** Streams one embedded EXIF thumbnail at a time, scores **subject-ROI acutance**, applies a **70% burst-relative cutoff**, assigns `1–10` ratings, selects **Top-3** per burst/scene, and stitches labeled **3x3 grids** (max `1536px` wide, `512px` per tile) into `.darkroom_work\grids\`.
- **Stage B (AI Vision + `--stage render`):** Inspects the 3x3 grids, writes per-frame categories, normalized `[x1, y1, x2, y2]` subject bounding boxes, and tailored tone/denoise/mask edits to `.darkroom_work\ai_decisions.json`, generates Darktable `.xmp` sidecars, renders 1280px previews via `darktable-cli` (max 2 workers with isolated `--configdir`s), and opens the Streamlit review/export dashboard.
- **Final Export (`--stage export`):** Exports sRGB JPEGs (`quality=95`, `2048px` default) organized into `.\exports\<category>\<stem>.jpg`.

## CLI Usage

From any `.ARW` / RAW shoot directory:

```powershell
# Stage A: 0-token local triage + 3x3 contact-sheet grids
C:\Tools\darkroom-ai\.venv\Scripts\python.exe C:\Tools\darkroom-ai\cli.py --stage triage .

# Stage B: Generate AI-tailored XMPs, render 1280px previews, and launch Streamlit UI
C:\Tools\darkroom-ai\.venv\Scripts\python.exe C:\Tools\darkroom-ai\cli.py --stage render .

# Final sRGB JPEG export into .\exports\<category>\
C:\Tools\darkroom-ai\.venv\Scripts\python.exe C:\Tools\darkroom-ai\cli.py --stage export .
```

## Categories

`birds`, `animals`, `insects`, `reptiles_amphibians`, `flora_flowers`, `people`, `landscapes/jungle`, `landscapes/sunset_sunrise`, `landscapes/waters`, `landscapes/hills_scenic`, `moon_astrophotography`.

## Module Map

- `GEMINI.md` — Permanent architecture, rules, and constraints.
- `cli.py` — `--stage triage|render|export` and subcommand CLI entrypoint.
- `triage.py` — Embedded EXIF thumbnail triage, subject-ROI acutance, 70% burst cutoff, Top-3 culling, 3x3 512px grids.
- `classifier.py` — 11-category taxonomy, heuristic fallback, and `ai_decisions.json` ingestion.
- `xmp_builder.py` — Darktable 5.6+ XMP sidecars with lens correction, subject-locked crop, and feathered radial masks.
- `dt_runner.py` — 2-worker isolated `darktable-cli` preview & export runner.
- `app.py` — Streamlit review, override, and export workbench.
- `blender_vse.py` — Optional Blender VSE + GPS route-map MP4 generator.
