"""Streaming RAW triage: EXIF extraction, embedded thumb decoding, subject-isolated blur filtering, Top-3 burst culling, and contact-sheet generation."""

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
        "contact_sheets_dir": work_dir / "contact_sheets",
        "xmp_dir": work_dir / "xmp",
        "blender_dir": work_dir / "blender",
        "exports_dir": root / EXPORTS_DIR_NAME,
        "manifest_path": work_dir / "triage_manifest.json",
    }


def ensure_work_dirs(target_dir: Path | str) -> dict[str, Path]:
    """Create `.darkroom_work/` and `exports/` directory trees inside `target_dir`."""
    paths = get_shoot_paths(target_dir)
    if not paths["root"].exists():
        raise FileNotFoundError(f"Target directory does not exist: {paths['root']}")
    for key in ("work_dir", "thumbs_dir", "contact_sheets_dir", "xmp_dir", "blender_dir", "exports_dir"):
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
        if isinstance(values, (list, tuple)) and values:
            item = values[0]
        else:
            item = values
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
        ref = str(ref_tag).strip().upper()
        if ref in ("S", "W"):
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
    Evaluate sharpness strictly on the isolated foreground/subject region.

    Prevents shallow-DOF wildlife shots with sharp subjects and smooth bokeh backgrounds
    from being falsely rejected for background blur.
    """
    work = _resize_max_edge(bgr, 640)
    gray = cv2.cvtColor(work, cv2.COLOR_BGR2GRAY)
    h, w = gray.shape

    gx = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)
    grad_mag = np.hypot(gx, gy)

    k = max(5, (min(h, w) // 18) | 1)
    energy = cv2.GaussianBlur(grad_mag, (k, k), 0)

    # Soft center-biased prior floored at 0.25 so off-center rule-of-thirds subjects still register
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

    ys_idx, xs_idx = np.where(subject_mask)
    if ys_idx.size and xs_idx.size:
        bbox = [
            round(float(xs_idx.min()) / w, 4),
            round(float(ys_idx.min()) / h, 4),
            round(float(xs_idx.max() + 1) / w, 4),
            round(float(ys_idx.max() + 1) / h, 4),
        ]
    else:
        bbox = [0.15, 0.15, 0.85, 0.85]

    total_px = float(gray.size)
    return {
        "subject_sharpness": subject_sharpness,
        "laplacian_var": round(lap_var, 2),
        "tenengrad": round(tenengrad, 2),
        "subject_bbox": bbox,
        "mean_luma": round(float(np.mean(gray)), 1),
        "highlight_clip_pct": round(100.0 * float(np.count_nonzero(gray >= 250)) / total_px, 2),
        "shadow_clip_pct": round(100.0 * float(np.count_nonzero(gray <= 5)) / total_px, 2),
    }


def _composite_quality(record: dict[str, Any]) -> float:
    """Compute burst-ranking score balancing subject sharpness and exposure integrity."""
    sharp = float(record.get("subject_sharpness", 0.0))
    hi_clip = float(record.get("highlight_clip_pct", 0.0))
    sh_clip = float(record.get("shadow_clip_pct", 0.0))
    return sharp - hi_clip * 8.0 - max(0.0, sh_clip - 20.0) * 2.0


def apply_burst_culling(
    records: list[dict[str, Any]],
    burst_gap_seconds: float = 2.5,
    top_n: int = 3,
    min_sharpness: float = 45.0,
) -> list[dict[str, Any]]:
    """
    Mark blurry shots as `Rejected_Blur`, group consecutive shots into bursts,
    and retain only the Top-N sharpest frames per burst.
    """
    valid: list[dict[str, Any]] = []
    for rec in records:
        rec["quality_score"] = round(_composite_quality(rec), 2)
        if float(rec.get("subject_sharpness", 0.0)) < min_sharpness or rec.get("thumb_missing"):
            rec["triage_status"] = "Rejected_Blur"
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
        ranked = sorted(group, key=lambda r: float(r.get("quality_score", 0.0)), reverse=True)
        for rank, rec in enumerate(ranked, start=1):
            rec["burst_id"] = burst_id
            rec["burst_size"] = len(group)
            rec["burst_rank"] = rank
            if rank <= top_n:
                rec["triage_status"] = "Keep"
                rec["keep"] = True
            else:
                rec["triage_status"] = "Culled_Burst"
                rec["keep"] = False

    return records


def build_contact_sheets(
    records: list[dict[str, Any]],
    output_dir: Path,
    thumb_size: int = 512,
    cols: int = 4,
    rows: int = 4,
    prefix: str = "contact_sheet",
) -> list[Path]:
    """
    Generate labeled contact-sheet grids of <= 512px thumbnails for low-token LLM vision or manual review.
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    for old_sheet in output_dir.glob(f"{prefix}_*.jpg"):
        old_sheet.unlink(missing_ok=True)

    if not records:
        return []

    per_sheet = max(1, cols * rows)
    label_h = 34
    cell_w = thumb_size
    cell_h = thumb_size + label_h
    pad = 8
    sheet_paths: list[Path] = []

    num_sheets = math.ceil(len(records) / per_sheet)
    for s_idx in range(num_sheets):
        chunk = records[s_idx * per_sheet : (s_idx + 1) * per_sheet]
        actual_rows = math.ceil(len(chunk) / cols)
        canvas_w = cols * cell_w + (cols + 1) * pad
        canvas_h = actual_rows * cell_h + (actual_rows + 1) * pad
        canvas = np.full((canvas_h, canvas_w, 3), 24, dtype=np.uint8)

        for i, rec in enumerate(chunk):
            r = i // cols
            c = i % cols
            x0 = pad + c * (cell_w + pad)
            y0 = pad + r * (cell_h + pad)

            thumb_path = Path(rec.get("thumb_path", ""))
            if thumb_path.exists():
                img = cv2.imread(str(thumb_path), cv2.IMREAD_COLOR)
            else:
                img = None

            if img is not None:
                fitted = _resize_max_edge(img, thumb_size)
                fh, fw = fitted.shape[:2]
                ox = x0 + (cell_w - fw) // 2
                oy = y0 + (thumb_size - fh) // 2
                canvas[oy : oy + fh, ox : ox + fw] = fitted
                del img, fitted
            else:
                cv2.rectangle(canvas, (x0, y0), (x0 + cell_w, y0 + thumb_size), (50, 50, 50), -1)

            focal = rec.get("focal_length_mm")
            focal_txt = f"{int(focal)}mm" if focal else "?mm"
            sharp = int(round(float(rec.get("subject_sharpness", 0.0))))
            global_idx = s_idx * per_sheet + i + 1
            label = f"#{global_idx:02d} {rec.get('stem', '')[:16]} | {focal_txt} | S:{sharp} | {rec.get('category', '')}"
            cv2.rectangle(canvas, (x0, y0 + thumb_size), (x0 + cell_w, y0 + cell_h), (36, 36, 36), -1)
            cv2.putText(
                canvas,
                label,
                (x0 + 6, y0 + thumb_size + 23),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.48,
                (235, 235, 235),
                1,
                cv2.LINE_AA,
            )

        out_path = output_dir / f"{prefix}_{s_idx + 1:02d}.jpg"
        cv2.imwrite(str(out_path), canvas, [cv2.IMWRITE_JPEG_QUALITY, 88])
        sheet_paths.append(out_path)
        del canvas
        gc.collect()

    return sheet_paths


def load_manifest(manifest_path: Path) -> dict[str, Any]:
    """Load `triage_manifest.json` if present, else return an empty structure."""
    if manifest_path.exists():
        return json.loads(manifest_path.read_text(encoding="utf-8"))
    return {"target_dir": str(manifest_path.parent.parent), "records": [], "contact_sheets": []}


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
    recursive: bool = False,
) -> dict[str, Any]:
    """
    Stream all RAW files in `target_dir` one image at a time, score subject-isolated blur,
    cull bursts to Top-N, cache thumbnails, and write `triage_manifest.json`.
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
                "subject_bbox": [0.15, 0.15, 0.85, 0.85],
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
                "category": "Unclassified",
                "category_confidence": 0.0,
                "category_reason": "",
                "crop_preset": "original",
                "exposure_ev": 0.25,
                "enable_subject_mask": True,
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
    )
    gc.collect()

    manifest = {
        "target_dir": str(paths["root"]),
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "params": {
            "burst_gap_seconds": burst_gap_seconds,
            "top_n": top_n,
            "min_sharpness": min_sharpness,
        },
        "summary": {
            "total": len(records),
            "keep": sum(1 for r in records if r["triage_status"] == "Keep"),
            "rejected_blur": sum(1 for r in records if r["triage_status"] == "Rejected_Blur"),
            "culled_burst": sum(1 for r in records if r["triage_status"] == "Culled_Burst"),
        },
        "contact_sheets": [],
        "records": records,
    }
    save_manifest(paths["manifest_path"], manifest)
    return manifest
