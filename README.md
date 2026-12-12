# Darkroom AI

Modular, non-destructive Python CLI + Streamlit photo-shoot triage, Darktable XMP generation, JPEG export, and optional Blender VSE video pipeline.

Designed for 16 GB RAM and 6 GB VRAM (RTX 3060) hardware limits:
- Streams **one embedded EXIF thumbnail at a time** in memory (never decodes full 26 MP RAW buffers during triage).
- Uses **subject-isolated sharpness scoring** so shallow-DOF wildlife/bird shots with creamy bokeh are preserved.
- Performs **Top-3 burst culling** by timestamp and sharpness.
- Generates **labeled 512px contact-sheet grids** for low-token LLM vision or human review.
- Caps `darktable-cli` at **2 parallel workers** with isolated `--configdir` folders.
- Keeps all working artifacts in `<TARGET_DIR>\.darkroom_work\` and final exports in `<TARGET_DIR>\exports\`, while keeping scripts and `.venv` cleanly inside `C:\Tools\darkroom-ai`.

## Quick Start

Activate `.venv` in `C:\Tools\darkroom-ai`:

```powershell
.\.venv\Scripts\Activate.ps1
python cli.py --help
```

### Run Full Pipeline on Any RAW Folder

```powershell
python cli.py "D:\Photos\Debrigarh_RAW"
```

### Subcommands

```powershell
# 1. Triage only (EXIF extraction, subject-blur filter, Top-3 burst culling, contact sheets)
python cli.py triage "D:\Photos\Debrigarh_RAW"

# 2. Classify & build contact sheets for ambiguous shots
python cli.py classify "D:\Photos\Debrigarh_RAW"

# 3. Generate XMP sidecars and export JPEGs via darktable-cli (max 2 workers)
python cli.py export "D:\Photos\Debrigarh_RAW" --max-edge 2048 --crop 3:2

# 4. Launch Streamlit review UI pointed at a shoot folder
python cli.py ui "D:\Photos\Debrigarh_RAW"

# 5. Optional: Build Blender VSE video recap (with GPS route card if GPS EXIF present)
python cli.py video "D:\Photos\Debrigarh_RAW" --render
```

## Project Structure

- `GEMINI.md` — Permanent darkroom rules, categories, XMP/export specs, and hardware constraints.
- `cli.py` — Unified CLI entrypoint.
- `triage.py` — Embedded thumbnail extraction, subject-isolated blur filtering, burst culling, contact-sheet builder.
- `classifier.py` — Category heuristics, confidence scoring, and contact-sheet override ingestion.
- `xmp_builder.py` — Darktable XMP generator (lens correction, tone/color, subject mask, crop).
- `dt_runner.py` — 2-worker isolated `darktable-cli` exporter.
- `app.py` — Streamlit interactive review and export dashboard.
- `blender_vse.py` — Optional Blender map/VSE video generator.
