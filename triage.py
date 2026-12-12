"""Streaming RAW triage: EXIF extraction, subject-ROI acutance, 70% burst cutoff, Top-3 culling, and 3x3 grids."""

from __future__ import annotations

import gc
import json
import math
from datetime import datetime
from pathlib import Path
from typing import Any

import cv2
import exifread
import numpy as np
import rawpy

RAW_EXTENSIONS = {".arw", ".cr2", ".cr3", ".nef", ".dng", ".raf", ".orf", ".rw2"}
WORK_DIR_NAME = ".darkroom_work"
EXPORTS_DIR_NAME = "exports"


def get_shoot_paths(target_dir: Path | str) -> dict[str, Path]:
    """Return canonical working and export paths inside the target RAW directory."""
    root = Path(target_dir).resolve()
    work_dir = root / WORK_DIR_NAME
    return {
        "root": root,
        "work_dir": work_dir,
        "thumbs_dir": work_dir / "thumbs",
        "grids_dir": work_dir / "grids",
        "contact_sheets_dir": work_dir / "grids",
        "previews_dir": work_dir / "previews",
        "xmp_dir": work_dir / "xmp",
        "blender_dir": work_dir / "blender",
        "exports_dir": root / EXPORTS_DIR_NAME,
        "manifest_path": work_dir / "triage_manifest.json",
        "ai_decisions_path": work_dir / "ai_decisions.json",
    }


def ensure_work_dirs(target_dir: Path | str) -> dict[str, Path]:
    """Create `.darkroom_work/` and `exports/` directory trees inside `target_dir`."""
    paths = get_shoot_paths(target_dir)
    if not paths["root"].exists():
        raise FileNotFoundError(f"Target directory does not exist: {paths['root']}")
    for key in ("work_dir", "thumbs_dir", "grids_dir", "previews_dir", "xmp_dir", "blender_dir", "exports_dir"):
        paths[key].mkdir(parents=True, exist_ok=True)
    return paths


def discover_raw_files(target_dir: Path | str, recursive: bool = False) -> list[Path]:
    """Discover source RAW files while skipping `.darkroom_work/` and `exports/`."""
    root = Path(target_dir).resolve()
    iterator = root.rglob("*") if recursive else root.iterdir()
    files: list[Path] = []
    for p in iterator:
        if not p.is_file():
            continue
        if WORK_DIR_NAME in p.parts or EXPORTS_DIR_NAME in p.parts:
            continue
        if p.suffix.lower() in RAW_EXTENSIONS:
            files.append(p)
    return sorted(files, key=lambda item: item.name.lower())


def _ratio_to_float(val: Any) -> float | None:
    """Convert an exifread Ratio or tag value to float safely."""
    try:
        values = getattr(val, "values", val)
        item = values[0] if isinstance(values, (list, tuple)) and values else values
        if hasattr(item, "num") and hasattr(item, "den"):
            return float(item.num) / float(item.den) if item.den else None
        return float(item)
    except (TypeError, ValueError, ZeroDivisionError):
        return None


def _gps_to_decimal(coord_tag: Any, ref_tag: Any) -> float | None:
    """Convert EXIF GPS DMS coordinates and N/S/E/W ref to signed decimal degrees."""
    if not coord_tag or not ref_tag:
        return None
    try:
        vals = coord_tag.values
        d = float(vals[0].num) / float(vals[0].den)
        m = float(vals[1].num) / float(vals[1].den)
        s = float(vals[2].num) / float(vals[2].den)
        decimal = d + m / 60.0 + s / 3600.0
        if str(ref_tag).strip().upper() in ("S", "W"):
            decimal = -decimal
        return round(decimal, 6)
    except (AttributeError, IndexError, TypeError, ZeroDivisionError):
        return None


def _parse_orientation(tags: dict[str, Any]) -> int:
    """Extract numeric EXIF orientation (default 1)."""
    tag = tags.get("Image Orientation")
    if not tag or not getattr(tag, "values", None):
        return 1
    try:
        return int(tag.values[0])
    except (TypeError, ValueError, IndexError):
        return 1


def extract_exif_metadata(raw_path: Path) -> dict[str, Any]:
    """Read lightweight EXIF metadata without loading image pixel buffers."""
    with raw_path.open("rb") as fh:
        tags = exifread.process_file(fh, details=False)

    dt_raw = str(tags.get("EXIF DateTimeOriginal") or tags.get("Image DateTime") or "").strip()
    dt_obj: datetime | None = None
    if dt_raw:
        for fmt in ("%Y:%m:%d %H:%M:%S", "%Y-%m-%d %H:%M:%S"):
            try:
                dt_obj = datetime.strptime(dt_raw, fmt)
                break
            except ValueError:
                continue
    if dt_obj is None:
        dt_obj = datetime.fromtimestamp(raw_path.stat().st_mtime)

    focal = _ratio_to_float(tags.get("EXIF FocalLength"))
    focal_35 = _ratio_to_float(tags.get("EXIF FocalLengthIn35mmFilm"))
    iso_val = _ratio_to_float(tags.get("EXIF ISOSpeedRatings"))
    exposure_s = _ratio_to_float(tags.get("EXIF ExposureTime"))
    aperture = _ratio_to_float(tags.get("EXIF FNumber"))

    shutter_str = str(tags.get("EXIF ExposureTime") or "").strip()
    if not shutter_str and exposure_s:
        shutter_str = f"1/{round(1.0 / exposure_s)}" if 0 < exposure_s < 1 else f"{exposure_s:.1f}s"

    return {
        "datetime_original": dt_obj.isoformat(timespec="seconds"),
        "timestamp": dt_obj.timestamp(),
        "camera_make": str(tags.get("Image Make") or "").strip(),
        "camera_model": str(tags.get("Image Model") or "").strip(),
        "lens_model": str(tags.get("EXIF LensModel") or tags.get("EXIF LensSpecification") or "").strip(),
        "focal_length_mm": round(focal, 1) if focal else None,
        "focal_length_35mm": round(focal_35, 1) if focal_35 else None,
        "iso": int(iso_val) if iso_val else None,
        "exposure_time_s": round(exposure_s, 6) if exposure_s else None,
        "shutter_speed": shutter_str,
        "aperture": round(aperture, 1) if aperture else None,
        "gps_lat": _gps_to_decimal(tags.get("GPS GPSLatitude"), tags.get("GPS GPSLatitudeRef")),
        "gps_lon": _gps_to_decimal(tags.get("GPS GPSLongitude"), tags.get("GPS GPSLongitudeRef")),
        "orientation": _parse_orientation(tags),
    }


def _apply_exif_orientation(img: np.ndarray, orientation: int) -> np.ndarray:
    """Rotate/flip an image array according to EXIF orientation tag."""
    if orientation == 3:
        return cv2.rotate(img, cv2.ROTATE_180)
    if orientation == 6:
        return cv2.rotate(img, cv2.ROTATE_90_CLOCKWISE)
    if orientation == 8:
        return cv2.rotate(img, cv2.ROTATE_90_COUNTERCLOCKWISE)
    if orientation == 2:
        return cv2.flip(img, 1)
    if orientation == 4:
        return cv2.flip(img, 0)
    return img


def _resize_max_edge(img: np.ndarray, max_edge: int) -> np.ndarray:
    """Resize BGR image proportionally so its longest edge is <= `max_edge`."""
    h, w = img.shape[:2]
    longest = max(h, w)
    if longest <= max_edge:
        return img
    scale = max_edge / float(longest)
    return cv2.resize(img, (max(1, int(round(w * scale))), max(1, int(round(h * scale)))), interpolation=cv2.INTER_AREA)


def extract_embedded_thumbnail(raw_path: Path, orientation: int = 1, max_edge: int = 1024) -> np.ndarray | None:
    """Extract only the embedded EXIF thumbnail from a RAW file without decoding full sensor data."""
    thumb_bytes: bytes | None = None
    bitmap_bgr: np.ndarray | None = None

    try:
        with rawpy.imread(str(raw_path)) as raw:
            thumb = raw.extract_thumb()
            if thumb.format == rawpy.ThumbFormat.JPEG:
                thumb_bytes = bytes(thumb.data)
            elif thumb.format == rawpy.ThumbFormat.BITMAP:
                bitmap_bgr = cv2.cvtColor(thumb.data, cv2.COLOR_RGB2BGR)
    except Exception:
        thumb_bytes = None
        bitmap_bgr = None

    if thumb_bytes is None and bitmap_bgr is None:
        try:
            with raw_path.open("rb") as fh:
                tags = exifread.process_file(fh, details=True)
            jpeg_thumb = tags.get("JPEGThumbnail")
            if isinstance(jpeg_thumb, (bytes, bytearray)):
                thumb_bytes = bytes(jpeg_thumb)
        except Exception:
            return None

    img: np.ndarray | None = bitmap_bgr
    if img is None and thumb_bytes is not None:
        buf = np.frombuffer(thumb_bytes, dtype=np.uint8)
        img = cv2.imdecode(buf, cv2.IMREAD_COLOR)
        del buf

    if img is None:
        return None

    img = _apply_exif_orientation(img, orientation)
    return _resize_max_edge(img, max_edge)


def score_subject_sharpness(bgr: np.ndarray) -> dict[str, Any]:
    """
    Evaluate subject-ROI acutance strictly inside the isolated foreground/subject mask.

    Prevents shallow-DOF wildlife shots with sharp subjects and creamy bokeh backgrounds
    from being penalized, while detecting soft, motion-blurred, and empty frames.
    """
    work = _resize_max_edge(bgr, 640)
    gray = cv2.cvtColor(work, cv2.COLOR_BGR2GRAY)
    h, w = gray.shape

    gx = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)
    grad_mag = np.hypot(gx, gy)

    k = max(5, (min(h, w) // 18) | 1)
    energy = cv2.GaussianBlur(grad_mag, (k, k), 0)

    ys, xs = np.ogrid[:h, :w]
    cy, cx = h * 0.5, w * 0.5
    sy, sx = max(1.0, h * 0.38), max(1.0, w * 0.38)
    center_prior = 0.25 + 0.75 * np.exp(-(((xs - cx) ** 2) / (2.0 * sx * sx) + ((ys - cy) ** 2) / (2.0 * sy * sy)))
    saliency = energy * center_prior

    thresh = float(np.percentile(saliency, 75))
    subject_mask = saliency >= thresh
    if int(np.count_nonzero(subject_mask)) < max(32, int(h * w * 0.03)):
        subject_mask = (((xs - cx) / max(1.0, w * 0.32)) ** 2 + ((ys - cy) / max(1.0, h * 0.32)) ** 2) <= 1.0

    lap = cv2.Laplacian(gray, cv2.CV_64F)
    lap_vals = lap[subject_mask]
    grad_sq_vals = (grad_mag * grad_mag)[subject_mask]

    lap_var = float(np.var(lap_vals)) if lap_vals.size else 0.0
    tenengrad = float(np.mean(grad_sq_vals)) if grad_sq_vals.size else 0.0
    subject_sharpness = round(lap_var * 0.75 + tenengrad * 0.04, 2)

    edge_density = float(np.mean(grad_mag > 18.0))
    is_empty = edge_density < 0.015 and float(np.std(gray)) < 14.0

    ys_idx, xs_idx = np.where(subject_mask)
    if ys_idx.size and xs_idx.size:
        bbox = [
            round(float(xs_idx.min()) / w, 4),
            round(float(ys_idx.min()) / h, 4),
            round(float(xs_idx.max() + 1) / w, 4),
            round(float(ys_idx.max() + 1) / h, 4),
        ]
    else:
        bbox = [0.20, 0.20, 0.80, 0.80]

    total_px = float(gray.size)
    return {
        "subject_sharpness": subject_sharpness,
        "laplacian_var": round(lap_var, 2),
        "tenengrad": round(tenengrad, 2),
        "edge_density": round(edge_density, 4),
        "is_empty_frame": is_empty,
        "subject_bbox": bbox,
        "mean_luma": round(float(np.mean(gray)), 1),
        "highlight_clip_pct": round(100.0 * float(np.count_nonzero(gray >= 250)) / total_px, 2),
        "shadow_clip_pct": round(100.0 * float(np.count_nonzero(gray <= 5)) / total_px, 2),
    }


def _composite_quality(record: dict[str, Any]) -> float:
    """Compute burst-ranking score balancing subject acutance and exposure headroom."""
    sharp = float(record.get("subject_sharpness", 0.0))
    hi_clip = float(record.get("highlight_clip_pct", 0.0))
    sh_clip = float(record.get("shadow_clip_pct", 0.0))
    return sharp - hi_clip * 8.0 - max(0.0, sh_clip - 20.0) * 2.0


def _compute_rating_1_10(sharp: float, max_shoot_sharp: float, hi_clip: float, sh_clip: float, keep: bool) -> int:
    """Compute an intuitive 1-10 rating from subject acutance and exposure balance."""
    if sharp <= 0:
        return 1
    ref = max(max_shoot_sharp, 120.0)
    norm = min(1.0, math.sqrt(sharp / ref))
    penalty = min(3.0, hi_clip * 0.15 + max(0.0, sh_clip - 25.0) * 0.05)
    raw_score = 2.0 + norm * 8.0 - penalty
    if not keep:
        raw_score = min(raw_score, 5.0)
    return max(1, min(10, int(round(raw_score))))


def apply_burst_culling(
    records: list[dict[str, Any]],
    burst_gap_seconds: float = 2.5,
    top_n: int = 3,
    min_sharpness: float = 45.0,
    burst_rel_cutoff: float = 0.70,
) -> list[dict[str, Any]]:
    """
    Filter out empty/blurred frames (absolute floor + 70% burst-relative acutance cutoff),
    cluster consecutive shots into bursts/scenes, compute 1-10 ratings, and retain Top-N per burst.
    """
    valid: list[dict[str, Any]] = []
    for rec in records:
        rec["quality_score"] = round(_composite_quality(rec), 2)
        if (
            float(rec.get("subject_sharpness", 0.0)) < min_sharpness
            or rec.get("thumb_missing")
            or rec.get("is_empty_frame")
        ):
            rec["triage_status"] = "Rejected_Empty" if rec.get("is_empty_frame") else "Rejected_Blur"
            rec["keep"] = False
            rec["burst_id"] = None
            rec["burst_size"] = 1
            rec["burst_rank"] = None
        else:
            valid.append(rec)

    valid.sort(key=lambda r: (float(r.get("timestamp", 0.0)), r.get("filename", "")))

    bursts: list[list[dict[str, Any]]] = []
    for rec in valid:
        if not bursts:
            bursts.append([rec])
            continue
        prev = bursts[-1][-1]
        dt = abs(float(rec.get("timestamp", 0.0)) - float(prev.get("timestamp", 0.0)))
        same_camera = (rec.get("camera_model") or "") == (prev.get("camera_model") or "")
        f1, f2 = rec.get("focal_length_mm"), prev.get("focal_length_mm")
        focal_close = True if (f1 is None or f2 is None) else abs(float(f1) - float(f2)) <= 5.0
        if dt <= burst_gap_seconds and same_camera and focal_close:
            bursts[-1].append(rec)
        else:
            bursts.append([rec])

    for idx, group in enumerate(bursts, start=1):
        burst_id = f"B{idx:04d}"
        max_sharp = max(float(r.get("subject_sharpness", 0.0)) for r in group)
        rel_floor = max_sharp * float(burst_rel_cutoff)
        ranked = sorted(group, key=lambda r: float(r.get("quality_score", 0.0)), reverse=True)
        for rank, rec in enumerate(ranked, start=1):
            rec["burst_id"] = burst_id
            rec["burst_size"] = len(group)
            rec["burst_rank"] = rank
            passes_rel = float(rec.get("subject_sharpness", 0.0)) >= rel_floor or rank == 1
            if not passes_rel:
                rec["triage_status"] = "Rejected_Blur"
                rec["keep"] = False
            elif rank <= top_n:
                rec["triage_status"] = "Keep"
                rec["keep"] = True
            else:
                rec["triage_status"] = "Culled_Burst"
                rec["keep"] = False

    max_shoot_sharp = max((float(r.get("subject_sharpness", 0.0)) for r in records), default=120.0)
    for rec in records:
        rec["rating_1_10"] = _compute_rating_1_10(
            float(rec.get("subject_sharpness", 0.0)),
            max_shoot_sharp,
            float(rec.get("highlight_clip_pct", 0.0)),
            float(rec.get("shadow_clip_pct", 0.0)),
            bool(rec.get("keep")),
        )

    return records


def build_contact_sheets(
    records: list[dict[str, Any]],
    output_dir: Path,
    thumb_size: int = 512,
    cols: int = 3,
    rows: int = 3,
    prefix: str = "grid",
) -> list[Path]:
    """
    Stitch Top-3 candidates into labeled 3x3 contact-sheet grids (max 1536px wide, 512px per tile).
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    for old_sheet in output_dir.glob("*.jpg"):
        old_sheet.unlink(missing_ok=True)

    if not records:
        return []

    tile_w = min(512, max(128, int(thumb_size)))
    tile_h = tile_w
    per_sheet = max(1, cols * rows)
    grid_paths: list[Path] = []

    num_sheets = math.ceil(len(records) / per_sheet)
    for s_idx in range(num_sheets):
        chunk = records[s_idx * per_sheet : (s_idx + 1) * per_sheet]
        actual_rows = math.ceil(len(chunk) / cols)
        canvas_w = min(1536, cols * tile_w)
        canvas_h = actual_rows * tile_h
        canvas = np.full((canvas_h, canvas_w, 3), 20, dtype=np.uint8)

        for i, rec in enumerate(chunk):
            r = i // cols
            c = i % cols
            x0 = c * tile_w
            y0 = r * tile_h

            thumb_path = Path(rec.get("thumb_path", ""))
            img = cv2.imread(str(thumb_path), cv2.IMREAD_COLOR) if thumb_path.exists() else None
            if img is not None:
                fitted = _resize_max_edge(img, tile_w)
                fh, fw = fitted.shape[:2]
                ox = x0 + (tile_w - fw) // 2
                oy = y0 + (tile_h - fh) // 2
                canvas[oy : oy + fh, ox : ox + fw] = fitted
                del img, fitted

            cv2.rectangle(canvas, (x0, y0), (x0 + tile_w - 1, y0 + tile_h - 1), (55, 55, 55), 1)
            bar_h = 30
            cv2.rectangle(canvas, (x0 + 1, y0 + tile_h - bar_h), (x0 + tile_w - 2, y0 + tile_h - 2), (18, 18, 18), -1)

            focal = rec.get("focal_length_mm")
            focal_txt = f"{int(focal)}mm" if focal else "?mm"
            ap_txt = f"f/{rec['aperture']}" if rec.get("aperture") else ""
            rating = rec.get("rating_1_10", 5)
            global_idx = s_idx * per_sheet + i + 1
            label = f"#{global_idx:02d} {rec.get('stem', '')[:14]} | {focal_txt} {ap_txt} | R:{rating}/10"
            cv2.putText(
                canvas,
                label,
                (x0 + 8, y0 + tile_h - 9),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.46,
                (238, 238, 238),
                1,
                cv2.LINE_AA,
            )

        out_path = output_dir / f"{prefix}_{s_idx + 1:02d}.jpg"
        cv2.imwrite(str(out_path), canvas, [cv2.IMWRITE_JPEG_QUALITY, 88])
        grid_paths.append(out_path)
        del canvas
        gc.collect()

    return grid_paths


def load_manifest(manifest_path: Path) -> dict[str, Any]:
    """Load `triage_manifest.json` if present, else return an empty structure."""
    if manifest_path.exists():
        return json.loads(manifest_path.read_text(encoding="utf-8"))
    return {"target_dir": str(manifest_path.parent.parent), "records": [], "grids": [], "contact_sheets": []}


def save_manifest(manifest_path: Path, data: dict[str, Any]) -> Path:
    """Persist `triage_manifest.json` with deterministic formatting."""
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(json.dumps(data, indent=2), encoding="utf-8")
    return manifest_path


def run_triage(
    target_dir: Path | str,
    burst_gap_seconds: float = 2.5,
    top_n: int = 3,
    min_sharpness: float = 45.0,
    burst_rel_cutoff: float = 0.70,
    recursive: bool = False,
    build_grids: bool = True,
) -> dict[str, Any]:
    """
    Stage A (0-token local triage): stream RAW thumbnails one image at a time,
    apply subject-ROI acutance + 70% burst-relative cutoff, compute 1-10 ratings,
    select Top-3 per burst/scene, and stitch 3x3 grids (<=1536px wide, 512px/tile) into `.darkroom_work/grids/`.
    """
    paths = ensure_work_dirs(target_dir)
    raw_files = discover_raw_files(paths["root"], recursive=recursive)

    records: list[dict[str, Any]] = []
    for idx, raw_path in enumerate(raw_files, start=1):
        exif = extract_exif_metadata(raw_path)
        thumb_bgr = extract_embedded_thumbnail(raw_path, orientation=exif.get("orientation", 1), max_edge=1024)

        thumb_path = paths["thumbs_dir"] / f"{raw_path.stem}.jpg"
        if thumb_bgr is not None:
            cv2.imwrite(str(thumb_path), thumb_bgr, [cv2.IMWRITE_JPEG_QUALITY, 90])
            metrics = score_subject_sharpness(thumb_bgr)
            thumb_missing = False
        else:
            metrics = {
                "subject_sharpness": 0.0,
                "laplacian_var": 0.0,
                "tenengrad": 0.0,
                "edge_density": 0.0,
                "is_empty_frame": True,
                "subject_bbox": [0.20, 0.20, 0.80, 0.80],
                "mean_luma": 0.0,
                "highlight_clip_pct": 0.0,
                "shadow_clip_pct": 0.0,
            }
            thumb_missing = True

        records.append(
            {
                "filename": raw_path.name,
                "stem": raw_path.stem,
                "raw_path": str(raw_path),
                "thumb_path": str(thumb_path),
                "thumb_missing": thumb_missing,
                **exif,
                **metrics,
                "category": "needs_review",
                "category_confidence": 0.0,
                "category_reason": "",
                "crop_preset": "original",
                "exposure_ev": 0.25,
                "highlight_recovery": 0.40,
                "shadow_lift": 0.0,
                "denoise_level": None,
                "sharpen_amount": None,
                "enable_subject_mask": True,
                "preview_path": None,
                "exported_path": None,
            }
        )

        del thumb_bgr
        if idx % 15 == 0:
            gc.collect()

    apply_burst_culling(
        records,
        burst_gap_seconds=burst_gap_seconds,
        top_n=top_n,
        min_sharpness=min_sharpness,
        burst_rel_cutoff=burst_rel_cutoff,
    )
    gc.collect()

    kept_records = [r for r in records if r.get("keep")]
    grid_paths: list[Path] = []
    if build_grids:
        grid_paths = build_contact_sheets(
            kept_records,
            paths["grids_dir"],
            thumb_size=512,
            cols=3,
            rows=3,
            prefix="grid",
        )

    manifest = {
        "target_dir": str(paths["root"]),
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "params": {
            "burst_gap_seconds": burst_gap_seconds,
            "top_n": top_n,
            "min_sharpness": min_sharpness,
            "burst_rel_cutoff": burst_rel_cutoff,
        },
        "summary": {
            "total": len(records),
            "keep": len(kept_records),
            "rejected_blur": sum(1 for r in records if r["triage_status"] == "Rejected_Blur"),
            "rejected_empty": sum(1 for r in records if r["triage_status"] == "Rejected_Empty"),
            "culled_burst": sum(1 for r in records if r["triage_status"] == "Culled_Burst"),
            "grid_count": len(grid_paths),
        },
        "grids": [str(p) for p in grid_paths],
        "contact_sheets": [str(p) for p in grid_paths],
        "records": records,
    }
    save_manifest(paths["manifest_path"], manifest)
    return manifest
