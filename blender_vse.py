"""Optional Blender VSE & GPS route-map video generator for exported darkroom shoots."""

from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from triage import get_shoot_paths, load_manifest

DEFAULT_BLENDER_ROOT = Path(r"C:\Program Files\Blender Foundation")


def find_blender_executable(explicit_path: str | Path | None = None) -> Path:
    """Locate Blender binary on PATH or standard Windows install directories."""
    if explicit_path:
        p = Path(explicit_path)
        if p.exists():
            return p
        raise FileNotFoundError(f"Blender executable not found at: {p}")

    found = shutil.which("blender")
    if found:
        return Path(found)

    if DEFAULT_BLENDER_ROOT.exists():
        for exe in sorted(DEFAULT_BLENDER_ROOT.glob("Blender*/blender.exe"), reverse=True):
            return exe

    raise FileNotFoundError(
        "Blender executable not found. Install Blender or pass --blender-path to render video."
    )


def _generate_intro_card(
    out_png: Path,
    title: str,
    gps_points: list[tuple[float, float, str]],
    width: int = 1920,
    height: int = 1080,
) -> Path:
    """
    Create a 1080p title / GPS route-map intro card in `.darkroom_work/blender/`.
    """
    canvas = np.full((height, width, 3), 18, dtype=np.uint8)

    cv2.putText(
        canvas,
        title,
        (90, 120),
        cv2.FONT_HERSHEY_SIMPLEX,
        1.8,
        (240, 240, 240),
        3,
        cv2.LINE_AA,
    )

    if len(gps_points) >= 2:
        cv2.putText(
            canvas,
            f"GPS Route Trace ({len(gps_points)} geotagged frames)",
            (94, 175),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.85,
            (170, 205, 235),
            2,
            cv2.LINE_AA,
        )
        lats = [p[0] for p in gps_points]
        lons = [p[1] for p in gps_points]
        min_lat, max_lat = min(lats), max(lats)
        min_lon, max_lon = min(lons), max(lons)
        span_lat = max(1e-5, max_lat - min_lat)
        span_lon = max(1e-5, max_lon - min_lon)

        pad_x, pad_y = 180, 240
        box_w, box_h = width - 2 * pad_x, height - pad_y - 120
        cv2.rectangle(canvas, (pad_x - 20, pad_y - 20), (pad_x + box_w + 20, pad_y + box_h + 20), (45, 48, 55), 2)

        pts_px: list[tuple[int, int]] = []
        for lat, lon, _ in gps_points:
            px = int(pad_x + ((lon - min_lon) / span_lon) * box_w)
            py = int(pad_y + (1.0 - (lat - min_lat) / span_lat) * box_h)
            pts_px.append((px, py))

        for i in range(1, len(pts_px)):
            cv2.line(canvas, pts_px[i - 1], pts_px[i], (90, 185, 255), 3, cv2.LINE_AA)
        for idx, (px, py) in enumerate(pts_px):
            color = (80, 230, 140) if idx == 0 else ((255, 110, 90) if idx == len(pts_px) - 1 else (230, 230, 230))
            cv2.circle(canvas, (px, py), 7 if idx in (0, len(pts_px) - 1) else 4, color, -1)
    else:
        cv2.putText(
            canvas,
            "Curated Darkroom AI Shoot Recap",
            (94, 185),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.9,
            (180, 180, 180),
            2,
            cv2.LINE_AA,
        )

    out_png.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_png), canvas)
    return out_png


def generate_vse_script(
    target_dir: Path | str,
    fps: int = 30,
    slide_seconds: float = 3.0,
    transition_seconds: float = 0.6,
    resolution: tuple[int, int] = (1920, 1080),
) -> dict[str, Any]:
    """
    Generate a standalone Blender VSE Python script in `<TARGET_DIR>/.darkroom_work/blender/build_vse_story.py`.
    """
    paths = get_shoot_paths(target_dir)
    paths["blender_dir"].mkdir(parents=True, exist_ok=True)
    video_dir = paths["exports_dir"] / "video"
    video_dir.mkdir(parents=True, exist_ok=True)

    manifest = load_manifest(paths["manifest_path"])
    records = sorted(
        [r for r in manifest.get("records", []) if r.get("keep")],
        key=lambda r: (float(r.get("timestamp", 0.0)), r.get("filename", "")),
    )

    image_entries: list[dict[str, str]] = []
    gps_points: list[tuple[float, float, str]] = []
    for rec in records:
        exp_path = rec.get("exported_path")
        if exp_path and Path(exp_path).exists():
            image_entries.append({"path": str(Path(exp_path).resolve()), "label": rec.get("stem", "")})
        if rec.get("gps_lat") is not None and rec.get("gps_lon") is not None:
            gps_points.append((float(rec["gps_lat"]), float(rec["gps_lon"]), rec.get("stem", "")))

    if not image_entries:
        for jpg in sorted(paths["exports_dir"].rglob("*.jpg")):
            if "video" not in jpg.parts:
                image_entries.append({"path": str(jpg.resolve()), "label": jpg.stem})

    intro_card = _generate_intro_card(
        paths["blender_dir"] / "intro_route_card.png",
        title=paths["root"].name,
        gps_points=gps_points,
        width=resolution[0],
        height=resolution[1],
    )

    out_mp4 = video_dir / "shoot_recap.mp4"
    blend_path = paths["blender_dir"] / "shoot_recap.blend"
    script_path = paths["blender_dir"] / "build_vse_story.py"

    config_payload = {
        "fps": int(fps),
        "width": int(resolution[0]),
        "height": int(resolution[1]),
        "slide_frames": max(15, int(round(slide_seconds * fps))),
        "fade_frames": max(1, int(round(transition_seconds * fps))),
        "intro_card": str(intro_card.resolve()),
        "images": image_entries,
        "output_mp4": str(out_mp4.resolve()),
        "blend_path": str(blend_path.resolve()),
    }
    config_json = paths["blender_dir"] / "vse_config.json"
    config_json.write_text(json.dumps(config_payload, indent=2), encoding="utf-8")

    blender_script = f'''"""Auto-generated Blender VSE timeline builder for {paths["root"].name}."""
import json
from pathlib import Path
import bpy

CFG = json.loads(Path(r"{config_json.resolve()}").read_text(encoding="utf-8"))

bpy.ops.wm.read_factory_settings(use_empty=True)
scene = bpy.context.scene
scene.render.resolution_x = CFG["width"]
scene.render.resolution_y = CFG["height"]
scene.render.resolution_percentage = 100
scene.render.fps = CFG["fps"]
scene.render.image_settings.file_format = "FFMPEG"
scene.render.ffmpeg.format = "MPEG4"
scene.render.ffmpeg.codec = "H264"
scene.render.ffmpeg.constant_rate_factor = "HIGH"
scene.render.filepath = CFG["output_mp4"]

if not scene.sequence_editor:
    scene.sequence_editor_create()
seq = scene.sequence_editor

slides = [{{"path": CFG["intro_card"], "label": "Intro"}}] + CFG["images"]
slide_len = CFG["slide_frames"]
fade_len = min(CFG["fade_frames"], max(1, slide_len // 3))

cur_frame = 1
prev_strip = None
for idx, item in enumerate(slides):
    channel = 1 if idx % 2 == 0 else 2
    start = cur_frame
    end = start + slide_len
    strip = seq.sequences.new_image(
        name=f"{{idx:03d}}_{{item['label'][:24]}}",
        filepath=item["path"],
        channel=channel,
        frame_start=start,
    )
    strip.frame_final_duration = slide_len

    # Subtle Ken Burns scale keyframes (skip on intro card)
    if idx > 0 and hasattr(strip, "transform"):
        strip.transform.scale_x = 1.0
        strip.transform.scale_y = 1.0
        strip.transform.keyframe_insert(data_path="scale_x", frame=start)
        strip.transform.keyframe_insert(data_path="scale_y", frame=start)
        strip.transform.scale_x = 1.06
        strip.transform.scale_y = 1.06
        strip.transform.keyframe_insert(data_path="scale_x", frame=end)
        strip.transform.keyframe_insert(data_path="scale_y", frame=end)

    if prev_strip is not None:
        seq.sequences.new_effect(
            name=f"Fade_{{idx:03d}}",
            type="GAMMA_CROSS",
            channel=3,
            frame_start=start,
            frame_end=start + fade_len,
            seq1=prev_strip,
            seq2=strip,
        )

    prev_strip = strip
    cur_frame = end - fade_len

scene.frame_start = 1
scene.frame_end = max(1, cur_frame + fade_len)
bpy.ops.wm.save_as_mainfile(filepath=CFG["blend_path"])
bpy.ops.render.render(animation=True)
'''
    script_path.write_text(blender_script, encoding="utf-8")
    return {
        "script_path": str(script_path),
        "config_path": str(config_json),
        "intro_card": str(intro_card),
        "output_mp4": str(out_mp4),
        "image_count": len(image_entries),
        "gps_points": len(gps_points),
    }


def run_blender_vse(
    target_dir: Path | str,
    render: bool = False,
    fps: int = 30,
    slide_seconds: float = 3.0,
    resolution: tuple[int, int] = (1920, 1080),
    blender_path: str | Path | None = None,
) -> dict[str, Any]:
    """Generate the Blender VSE script and optionally execute headless Blender rendering."""
    info = generate_vse_script(
        target_dir,
        fps=fps,
        slide_seconds=slide_seconds,
        resolution=resolution,
    )
    info["rendered"] = False
    if not render:
        return info

    blender_exe = find_blender_executable(blender_path)
    cmd = [str(blender_exe), "--background", "--python", info["script_path"]]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    info["rendered"] = proc.returncode == 0 and Path(info["output_mp4"]).exists()
    info["returncode"] = proc.returncode
    info["stderr"] = (proc.stderr or "")[-600:]
    return info
