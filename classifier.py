"""Shoot category taxonomy, EXIF pre-classification, and AI vision `ai_decisions.json` ingestion."""

from __future__ import annotations

import gc
import json
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from triage import build_contact_sheets, get_shoot_paths, load_manifest, save_manifest

CATEGORIES = [
    "birds",
    "animals",
    "insects",
    "reptiles_amphibians",
    "flora_flowers",
    "people",
    "landscapes/jungle",
    "landscapes/sunset_sunrise",
    "landscapes/waters",
    "landscapes/hills_scenic",
    "moon_astrophotography",
    "general",
    "needs_review",
]

NON_EXPORT_STATUSES = {"Rejected_Blur", "Rejected_Empty", "Culled_Burst"}


def _estimate_skin_fraction(bgr: np.ndarray) -> float:
    """Estimate skin-tone pixel fraction inside the central 60% of a thumbnail."""
    h, w = bgr.shape[:2]
    crop = bgr[int(h * 0.2) : int(h * 0.8), int(w * 0.2) : int(w * 0.8)]
    if crop.size == 0:
        return 0.0
    ycrcb = cv2.cvtColor(crop, cv2.COLOR_BGR2YCrCb)
    mask = cv2.inRange(ycrcb, np.array([40, 133, 77]), np.array([255, 173, 127]))
    return float(np.count_nonzero(mask)) / float(mask.size)


def _estimate_scene_color_cues(bgr: np.ndarray) -> dict[str, float]:
    """Return lightweight HSV fractions for green foliage, blue sky/water, warm sunset, and night darks."""
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    total = float(hsv.shape[0] * hsv.shape[1]) or 1.0
    green = float(np.count_nonzero(cv2.inRange(hsv, np.array([28, 35, 30]), np.array([90, 255, 255])))) / total
    blue = float(np.count_nonzero(cv2.inRange(hsv, np.array([92, 40, 60]), np.array([130, 255, 255])))) / total
    warm = float(np.count_nonzero(cv2.inRange(hsv, np.array([0, 70, 80]), np.array([24, 255, 255])))) / total
    dark = float(np.count_nonzero(hsv[:, :, 2] < 35)) / total
    return {"green": green, "blue": blue, "warm": warm, "dark": dark}


def classify_record(
    record: dict[str, Any],
    confidence_threshold: float = 0.60,
    load_thumb: bool = True,
) -> tuple[str, float, str]:
    """
    Lightweight EXIF + color heuristic pre-classification for fallback or initial hints.
    In the two-stage `/darkroom` workflow, Stage B AI vision overrides this via `ai_decisions.json`.
    """
    if record.get("triage_status") in NON_EXPORT_STATUSES:
        return str(record["triage_status"]), 1.0, "Excluded by triage"

    focal = float(record.get("focal_length_35mm") or record.get("focal_length_mm") or 0.0)
    aperture = float(record.get("aperture") or 0.0)
    exposure_s = float(record.get("exposure_time_s") or 0.0)
    iso_val = int(record.get("iso") or 0)
    lens_lower = str(record.get("lens_model") or "").lower()

    skin_frac = 0.0
    cues = {"green": 0.0, "blue": 0.0, "warm": 0.0, "dark": 0.0}
    if load_thumb:
        thumb_path = Path(record.get("thumb_path", ""))
        if thumb_path.exists():
            img = cv2.imread(str(thumb_path), cv2.IMREAD_COLOR)
            if img is not None:
                skin_frac = _estimate_skin_fraction(img)
                cues = _estimate_scene_color_cues(img)
                del img

    if cues["dark"] > 0.72 and (iso_val >= 1600 or focal >= 300):
        return "moon_astrophotography", 0.72, "Dark-frame / night sky heuristic"

    if "macro" in lens_lower:
        return "flora_flowers", 0.70, f"Macro lens detected ({record.get('lens_model')})"

    if focal >= 350 and (exposure_s == 0.0 or exposure_s <= 1.0 / 320.0):
        return "birds", 0.78, f"Super-telephoto {int(focal)}mm + fast shutter"

    if focal >= 200:
        if cues["blue"] > 0.22 and exposure_s and exposure_s <= 1.0 / 640.0:
            return "birds", 0.72, f"Telephoto {int(focal)}mm against sky"
        if 150 <= focal < 350 and cues["green"] > 0.15:
            return "animals", 0.65, f"Telephoto {int(focal)}mm in foliage"
        return "needs_review", 0.45, f"Ambiguous telephoto ({int(focal)}mm)"

    if 0 < focal <= 38:
        if cues["warm"] > 0.28:
            return "landscapes/sunset_sunrise", 0.72, f"Wide {int(focal)}mm warm sky"
        if cues["green"] > 0.30:
            return "landscapes/jungle", 0.70, f"Wide {int(focal)}mm dense foliage"
        if cues["blue"] > 0.32:
            return "landscapes/waters", 0.66, f"Wide {int(focal)}mm water/sky"
        if aperture == 0.0 or aperture >= 5.6:
            return "landscapes/hills_scenic", 0.65, f"Wide {int(focal)}mm scenic"

    if 35 <= focal <= 90 and skin_frac >= 0.14 and (aperture == 0.0 or aperture <= 4.0):
        return "people", 0.72, f"Portrait range {int(focal)}mm"

    if confidence_threshold > 0.50:
        return "needs_review", 0.45, "Needs AI vision inspection"
    return "general", 0.50, "Default fallback category"


def _normalize_bbox(bbox: Any) -> list[float] | None:
    """Validate normalized `[x1, y1, x2, y2]` bounding box in `[0.0, 1.0]`."""
    if not isinstance(bbox, (list, tuple)) or len(bbox) != 4:
        return None
    try:
        x1, y1, x2, y2 = [max(0.0, min(1.0, float(v))) for v in bbox]
    except (TypeError, ValueError):
        return None
    if x2 <= x1 or y2 <= y1:
        return None
    return [round(x1, 4), round(y1, 4), round(x2, 4), round(y2, 4)]


def load_ai_decisions(target_dir: Path | str) -> dict[str, Any]:
    """Load `.darkroom_work/ai_decisions.json` if present."""
    paths = get_shoot_paths(target_dir)
    ai_path = paths["ai_decisions_path"]
    if not ai_path.exists():
        return {"notes": "", "decisions": {}}
    raw = json.loads(ai_path.read_text(encoding="utf-8"))
    if isinstance(raw, dict) and "decisions" in raw and isinstance(raw["decisions"], dict):
        return raw
    if isinstance(raw, dict):
        return {"notes": "", "decisions": raw}
    return {"notes": "", "decisions": {}}


def merge_ai_decisions(target_dir: Path | str) -> dict[str, Any]:
    """
    Merge Stage B AI vision decisions from `ai_decisions.json` into `triage_manifest.json`.
    """
    paths = get_shoot_paths(target_dir)
    manifest = load_manifest(paths["manifest_path"])
    ai_payload = load_ai_decisions(target_dir)
    decisions = ai_payload.get("decisions", {})
    if not decisions:
        return manifest

    copy_fields = (
        "keep",
        "species_or_subject",
        "crop_preset",
        "exposure_ev",
        "highlight_recovery",
        "shadow_lift",
        "vibrance",
        "denoise_level",
        "sharpen_amount",
        "mask_exposure_lift",
        "mask_bg_darken_ev",
        "mask_feather",
        "enable_subject_mask",
        "notes",
    )

    for rec in manifest.get("records", []):
        patch = decisions.get(rec["stem"]) or decisions.get(rec["filename"])
        if not isinstance(patch, dict):
            continue

        cat = str(patch.get("category") or "").strip().strip("/")
        if cat:
            rec["category"] = cat
            rec["category_confidence"] = 1.0
            rec["category_reason"] = patch.get("notes") or "AI vision decision"

        bbox = _normalize_bbox(patch.get("subject_bbox"))
        if bbox is not None:
            rec["subject_bbox"] = bbox

        if "rating" in patch and patch["rating"] is not None:
            rec["rating_1_10"] = max(1, min(10, int(round(float(patch["rating"])))))

        for field in copy_fields:
            if field in patch and patch[field] is not None:
                rec[field] = patch[field]

        if patch.get("keep") is True and rec.get("triage_status") in NON_EXPORT_STATUSES:
            rec["triage_status"] = "Keep"
        elif patch.get("keep") is False:
            rec["triage_status"] = "Rejected_AI"

        rec["ai_reviewed"] = True

    manifest["ai_notes"] = ai_payload.get("notes", "")
    manifest["category_counts"] = _count_categories(manifest.get("records", []))
    save_manifest(paths["manifest_path"], manifest)
    return manifest


def classify_manifest(
    target_dir: Path | str,
    confidence_threshold: float = 0.60,
    build_sheets: bool = True,
    sheet_thumb_size: int = 512,
    preserve_manual: bool = True,
) -> dict[str, Any]:
    """
    Classify kept frames using heuristics (preserving AI/manual overrides) and refresh 3x3 grids.
    """
    paths = get_shoot_paths(target_dir)
    manifest = load_manifest(paths["manifest_path"])
    records = manifest.get("records", [])

    for idx, rec in enumerate(records, start=1):
        if preserve_manual and (rec.get("manual_override") or rec.get("ai_reviewed")):
            continue
        cat, conf, reason = classify_record(rec, confidence_threshold=confidence_threshold, load_thumb=True)
        rec["category"] = cat
        rec["category_confidence"] = round(conf, 2)
        rec["category_reason"] = reason
        if idx % 20 == 0:
            gc.collect()

    kept_records = [r for r in records if r.get("keep")]
    sheets: list[Path] = []
    if build_sheets:
        sheets = build_contact_sheets(
            kept_records,
            paths["grids_dir"],
            thumb_size=sheet_thumb_size,
            cols=3,
            rows=3,
            prefix="grid",
        )

    manifest["grids"] = [str(p) for p in sheets]
    manifest["contact_sheets"] = [str(p) for p in sheets]
    manifest["category_counts"] = _count_categories(records)
    save_manifest(paths["manifest_path"], manifest)
    return manifest


def _count_categories(records: list[dict[str, Any]]) -> dict[str, int]:
    """Count kept records by category and rejected records by triage status."""
    counts: dict[str, int] = {}
    for rec in records:
        key = rec.get("category", "needs_review") if rec.get("keep") else rec.get("triage_status", "Rejected")
        counts[key] = counts.get(key, 0) + 1
    return counts


def apply_review_overrides(target_dir: Path | str, overrides: dict[str, dict[str, Any]]) -> dict[str, Any]:
    """
    Apply per-file overrides (keyed by `stem` or `filename`) from Streamlit UI or CLI.
    """
    paths = get_shoot_paths(target_dir)
    manifest = load_manifest(paths["manifest_path"])
    for rec in manifest.get("records", []):
        patch = overrides.get(rec["stem"]) or overrides.get(rec["filename"])
        if not patch:
            continue
        for field in (
            "category",
            "keep",
            "crop_preset",
            "exposure_ev",
            "highlight_recovery",
            "shadow_lift",
            "denoise_level",
            "enable_subject_mask",
        ):
            if field in patch:
                rec[field] = patch[field]
        if patch.get("keep") is True and rec.get("triage_status") in NON_EXPORT_STATUSES:
            rec["triage_status"] = "Keep"
        rec["manual_override"] = True

    manifest["category_counts"] = _count_categories(manifest.get("records", []))
    save_manifest(paths["manifest_path"], manifest)
    return manifest
