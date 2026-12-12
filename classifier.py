"""Rule-based EXIF + lightweight visual classifier with contact-sheet batching for ambiguous shots."""

from __future__ import annotations

import gc
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from triage import build_contact_sheets, get_shoot_paths, load_manifest, save_manifest

CATEGORIES = [
    "Birds",
    "Mammals_Wildlife",
    "Landscape_Habitat",
    "Macro_Detail",
    "People_Field",
    "General",
    "Needs_Review",
]

NON_EXPORT_STATUSES = {"Rejected_Blur", "Culled_Burst"}


def _estimate_skin_fraction(bgr: np.ndarray) -> float:
    """Estimate skin-tone pixel fraction inside the central 60% of a thumbnail."""
    h, w = bgr.shape[:2]
    crop = bgr[int(h * 0.2) : int(h * 0.8), int(w * 0.2) : int(w * 0.8)]
    if crop.size == 0:
        return 0.0
    ycrcb = cv2.cvtColor(crop, cv2.COLOR_BGR2YCrCb)
    mask = cv2.inRange(ycrcb, np.array([40, 133, 77]), np.array([255, 173, 127]))
    return float(np.count_nonzero(mask)) / float(mask.size)


def _estimate_green_sky_fraction(bgr: np.ndarray) -> tuple[float, float]:
    """Return (foliage_green_frac, blue_sky_frac) for habitat vs wildlife separation."""
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    green = cv2.inRange(hsv, np.array([28, 35, 30]), np.array([90, 255, 255]))
    blue = cv2.inRange(hsv, np.array([92, 40, 60]), np.array([130, 255, 255]))
    total = float(hsv.shape[0] * hsv.shape[1]) or 1.0
    return float(np.count_nonzero(green)) / total, float(np.count_nonzero(blue)) / total


def classify_record(
    record: dict[str, Any],
    confidence_threshold: float = 0.60,
    load_thumb: bool = True,
) -> tuple[str, float, str]:
    """
    Classify a single triaged frame using EXIF lens/exposure heuristics and lightweight thumb cues.
    Low-confidence shots are routed to `Needs_Review` for contact-sheet vision review.
    """
    if record.get("triage_status") in NON_EXPORT_STATUSES:
        return str(record["triage_status"]), 1.0, "Excluded by triage"

    focal = float(record.get("focal_length_35mm") or record.get("focal_length_mm") or 0.0)
    aperture = float(record.get("aperture") or 0.0)
    exposure_s = float(record.get("exposure_time_s") or 0.0)
    lens_lower = str(record.get("lens_model") or "").lower()

    skin_frac = 0.0
    green_frac, sky_frac = 0.0, 0.0
    if load_thumb:
        thumb_path = Path(record.get("thumb_path", ""))
        if thumb_path.exists():
            img = cv2.imread(str(thumb_path), cv2.IMREAD_COLOR)
            if img is not None:
                skin_frac = _estimate_skin_fraction(img)
                green_frac, sky_frac = _estimate_green_sky_fraction(img)
                del img

    if "macro" in lens_lower:
        return "Macro_Detail", 0.85, f"Macro lens detected ({record.get('lens_model')})"

    if focal >= 350 and (exposure_s == 0.0 or exposure_s <= 1.0 / 320.0):
        return "Birds", 0.80, f"Super-telephoto {int(focal)}mm + fast shutter"

    if focal >= 200:
        if sky_frac > 0.22 and exposure_s and exposure_s <= 1.0 / 640.0:
            return "Birds", 0.72, f"Telephoto {int(focal)}mm against sky + fast shutter"
        if 150 <= focal < 350 and green_frac > 0.15:
            return "Mammals_Wildlife", 0.68, f"Telephoto {int(focal)}mm with habitat foliage"
        return "Needs_Review", 0.48, f"Ambiguous telephoto ({int(focal)}mm) — review bird vs mammal"

    if 0 < focal <= 38 and (aperture == 0.0 or aperture >= 5.6):
        return "Landscape_Habitat", 0.78, f"Wide focal {int(focal)}mm at f/{aperture or '?'}"

    if 35 <= focal <= 90 and skin_frac >= 0.14 and (aperture == 0.0 or aperture <= 4.0):
        return "People_Field", 0.72, f"Portrait range {int(focal)}mm with skin-tone presence"

    if 50 <= focal <= 110 and green_frac >= 0.30 and (aperture == 0.0 or aperture <= 4.0):
        return "Macro_Detail", 0.62, f"Close-range flora/detail heuristic ({int(focal)}mm)"

    if 0 < focal <= 70 and (green_frac + sky_frac) >= 0.35:
        return "Landscape_Habitat", 0.64, f"Habitat scene ({int(focal)}mm)"

    if confidence_threshold > 0.50:
        return "Needs_Review", 0.45, "Low heuristic confidence — routed to contact sheet"
    return "General", 0.50, "Default fallback category"


def classify_manifest(
    target_dir: Path | str,
    confidence_threshold: float = 0.60,
    build_sheets: bool = True,
    sheet_thumb_size: int = 512,
    preserve_manual: bool = True,
) -> dict[str, Any]:
    """
    Classify kept frames in `triage_manifest.json` and build labeled 512px contact sheets
    for `Needs_Review` shots.
    """
    paths = get_shoot_paths(target_dir)
    manifest = load_manifest(paths["manifest_path"])
    records = manifest.get("records", [])

    for idx, rec in enumerate(records, start=1):
        if preserve_manual and rec.get("manual_override"):
            continue
        cat, conf, reason = classify_record(rec, confidence_threshold=confidence_threshold, load_thumb=True)
        rec["category"] = cat
        rec["category_confidence"] = round(conf, 2)
        rec["category_reason"] = reason
        if idx % 20 == 0:
            gc.collect()

    review_records = [r for r in records if r.get("keep") and r.get("category") == "Needs_Review"]
    sheets: list[Path] = []
    if build_sheets:
        sheets = build_contact_sheets(
            review_records,
            paths["contact_sheets_dir"],
            thumb_size=sheet_thumb_size,
            cols=4,
            rows=4,
            prefix="contact_sheet",
        )

    manifest["contact_sheets"] = [str(p) for p in sheets]
    manifest["category_counts"] = _count_categories(records)
    save_manifest(paths["manifest_path"], manifest)
    return manifest


def _count_categories(records: list[dict[str, Any]]) -> dict[str, int]:
    """Count kept records by category."""
    counts: dict[str, int] = {}
    for rec in records:
        key = rec.get("category", "Unclassified") if rec.get("keep") else rec.get("triage_status", "Rejected")
        counts[key] = counts.get(key, 0) + 1
    return counts


def apply_review_overrides(target_dir: Path | str, overrides: dict[str, dict[str, Any]]) -> dict[str, Any]:
    """
    Apply per-file overrides (keyed by `stem` or `filename`) from contact-sheet review or UI.

    Supported override keys: `category`, `keep`, `crop_preset`, `exposure_ev`, `enable_subject_mask`.
    """
    paths = get_shoot_paths(target_dir)
    manifest = load_manifest(paths["manifest_path"])
    for rec in manifest.get("records", []):
        patch = overrides.get(rec["stem"]) or overrides.get(rec["filename"])
        if not patch:
            continue
        for field in ("category", "keep", "crop_preset", "exposure_ev", "enable_subject_mask"):
            if field in patch:
                rec[field] = patch[field]
        if patch.get("keep") is True and rec.get("triage_status") in NON_EXPORT_STATUSES:
            rec["triage_status"] = "Keep"
        rec["manual_override"] = True

    manifest["category_counts"] = _count_categories(manifest.get("records", []))
    save_manifest(paths["manifest_path"], manifest)
    return manifest
