"""Programmatic Darktable 5.6+ XMP sidecar generator locked to AI subject bounding boxes and tone parameters."""

from __future__ import annotations

import base64
import struct
import zlib
from pathlib import Path
from typing import Any
from xml.sax.saxutils import escape

from classifier import merge_ai_decisions
from triage import get_shoot_paths, load_manifest, save_manifest

DEFAULT_BLENDOP = "gz08eJxjYGBgYAFiCQYYOOHEgAZY0QWAgBGLGANDgz0Ej1Q+dlAx68oBEMbFxwX+AwGIBgCbGCeh"
BLENDOFF_MULTIPLY_SAFE = "gz10eJxjYGBgYAJiCQYYOOHEgAZY0QWAgBGLGANDgz0Ej1Q+dcF/IADRAG2yHQc="

DEFAULT_FILMICRGB_GZ = (
    "gz02eJybNXOyIwPDggP//9c7MICBA5A+4QTBEDALqEZ/WYUNSEyWzcKB67qyzb//++3//39/"
    "ECR/9oyPHTOQZgFiRqgeRiQ2DDBBaQBDqRgG"
)

_BASE_COLORBALANCE_FLOATS = [
    0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
    1.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.10, 0.0, 0.0, 0.0, 0.0,
    0.0, 0.0, 0.0, 0.0, 0.1845, 0.20, 0.1845, 0.0, 0.0,
]

CATEGORY_PRESETS: dict[str, dict[str, Any]] = {
    "birds": {"vibrance": 0.11, "clarity": 0.20, "exposure_ev": 0.25, "shadow_lift": 0.06, "bg_darken_ev": -0.38},
    "animals": {"vibrance": 0.10, "clarity": 0.18, "exposure_ev": 0.25, "shadow_lift": 0.05, "bg_darken_ev": -0.35},
    "insects": {"vibrance": 0.12, "clarity": 0.22, "exposure_ev": 0.20, "shadow_lift": 0.05, "bg_darken_ev": -0.32},
    "reptiles_amphibians": {"vibrance": 0.10, "clarity": 0.18, "exposure_ev": 0.25, "shadow_lift": 0.06, "bg_darken_ev": -0.32},
    "flora_flowers": {"vibrance": 0.12, "clarity": 0.16, "exposure_ev": 0.20, "shadow_lift": 0.04, "bg_darken_ev": -0.25},
    "people": {"vibrance": 0.06, "clarity": 0.08, "exposure_ev": 0.30, "shadow_lift": 0.05, "bg_darken_ev": -0.20},
    "landscapes/jungle": {"vibrance": 0.10, "clarity": 0.18, "exposure_ev": 0.20, "shadow_lift": 0.07, "bg_darken_ev": 0.0},
    "landscapes/sunset_sunrise": {"vibrance": 0.14, "clarity": 0.14, "exposure_ev": 0.10, "shadow_lift": 0.08, "bg_darken_ev": 0.0},
    "landscapes/waters": {"vibrance": 0.10, "clarity": 0.16, "exposure_ev": 0.15, "shadow_lift": 0.05, "bg_darken_ev": 0.0},
    "landscapes/hills_scenic": {"vibrance": 0.11, "clarity": 0.18, "exposure_ev": 0.20, "shadow_lift": 0.05, "bg_darken_ev": 0.0},
    "moon_astrophotography": {"vibrance": 0.04, "clarity": 0.24, "exposure_ev": 0.05, "shadow_lift": 0.0, "bg_darken_ev": 0.0},
    "general": {"vibrance": 0.08, "clarity": 0.12, "exposure_ev": 0.25, "shadow_lift": 0.04, "bg_darken_ev": 0.0},
    "needs_review": {"vibrance": 0.08, "clarity": 0.12, "exposure_ev": 0.25, "shadow_lift": 0.04, "bg_darken_ev": 0.0},
}

ASPECT_RATIOS: dict[str, tuple[int, int] | None] = {
    "original": None,
    "3:2": (3, 2),
    "16:9": (16, 9),
    "4:5": (4, 5),
    "1:1": (1, 1),
}


def _encode_dt_gz(raw_bytes: bytes) -> str:
    """Encode raw binary IOP struct bytes using Darktable's `gzNN<base64>` format."""
    compressed = zlib.compress(raw_bytes)
    factor = max(1, (len(raw_bytes) + len(compressed) - 1) // len(compressed) + 1)
    return f"gz{factor:02d}" + base64.b64encode(compressed).decode("ascii")


def _encode_highlights_params(recovery_strength: float = 0.45) -> str:
    """Encode Darktable `highlights` modversion=4 (48 bytes, inpaint opposed + highlight recovery)."""
    strength = max(0.0, min(1.0, float(recovery_strength)))
    return struct.pack(
        "<ifffffiiffff",
        5,
        1.0,
        0.0,
        0.0,
        1.0,
        0.0,
        30,
        6,
        strength,
        2.0,
        0.0,
        0.0,
    ).hex()


def _encode_exposure_params(exposure_ev: float) -> str:
    """Encode Darktable `exposure` modversion=6 (24 bytes)."""
    return struct.pack("<iffffi", 0, -0.000244140625, float(exposure_ev), 50.0, -4.0, 0).hex()


def _encode_colorbalancergb_params(vibrance: float, shadow_lift: float = 0.05) -> str:
    """Encode Darktable `colorbalancergb` modversion=5 (132 bytes) with shadow lift & vibrance."""
    floats = list(_BASE_COLORBALANCE_FLOATS)
    floats[0] = max(-0.25, min(0.35, float(shadow_lift)))
    floats[19] = max(-0.30, min(0.35, float(vibrance)))
    return _encode_dt_gz(struct.pack("<33f", *floats))


def _encode_diffuse_params(sharpen_amount: float = 0.35) -> str:
    """Encode Darktable `diffuse` modversion=2 (60 bytes) for crisp micro-contrast & edge recovery."""
    sharp = max(0.0, min(1.0, float(sharpen_amount)))
    return struct.pack(
        "<iiiffffffffffff",
        20,
        0,
        2,
        1.2 + sharp * 0.8,
        -0.05,
        0.0,
        3.0,
        0.0,
        0.0,
        0.0,
        0.015 + sharp * 0.02,
        0.03 + sharp * 0.03,
        -0.10 - sharp * 0.04,
        0.03,
        0.0,
    ).hex()


def _encode_bilat_params(strength: float) -> str:
    """Encode Darktable `bilat` (local contrast) modversion=3 (20 bytes)."""
    return struct.pack("<iffff", 1, 0.5, 0.5, max(0.0, min(0.6, float(strength))), 0.5).hex()


def _encode_lens_params(camera_model: str, lens_model: str, focal_mm: float, aperture: float) -> str:
    """Encode Darktable `lens` modversion=10 (356 bytes) using EXIF camera and lens metadata."""
    header = struct.pack(
        "<iiifffffi",
        0,
        7,
        0,
        1.0,
        float(focal_mm or 50.0),
        float(aperture or 5.6),
        10.0,
        1.0,
        1,
    )
    cam_bytes = camera_model.encode("utf-8", errors="ignore")[:127].ljust(128, b"\x00")
    lens_bytes = lens_model.encode("utf-8", errors="ignore")[:127].ljust(128, b"\x00")
    tail = struct.pack("<7fi7f", 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1, 1.0, 0.0, 0.5, 0.5, 0.0, 0.0, 0.0)
    raw = (header + cam_bytes + lens_bytes + tail)[:356].ljust(356, b"\x00")
    return _encode_dt_gz(raw)


def compute_crop_box(
    crop_preset: str = "original",
    subject_bbox: list[float] | None = None,
    auto_center_subject: bool = True,
    img_aspect: float = 1.5,
) -> tuple[float, float, float, float, int, int]:
    """
    Compute normalized crop bounds `(left, top, right, bottom, ratio_d, ratio_n)`
    locked onto the AI-detected `subject_bbox` when provided.
    """
    ratio = ASPECT_RATIOS.get(crop_preset)
    if ratio is None:
        return (0.0, 0.0, 1.0, 1.0, 0, 0)

    rw, rh = ratio
    target_aspect = rw / float(rh)

    if target_aspect >= img_aspect:
        cw = 1.0
        ch = min(1.0, img_aspect / target_aspect)
    else:
        ch = 1.0
        cw = min(1.0, target_aspect / img_aspect)

    cx, cy = 0.5, 0.5
    if auto_center_subject and subject_bbox and len(subject_bbox) == 4:
        sx1, sy1, sx2, sy2 = [float(v) for v in subject_bbox]
        cx = (sx1 + sx2) * 0.5
        cy = (sy1 + sy2) * 0.5

    left = max(0.0, min(1.0 - cw, cx - cw * 0.5))
    top = max(0.0, min(1.0 - ch, cy - ch * 0.5))
    return (round(left, 4), round(top, 4), round(left + cw, 4), round(top + ch, 4), rw, rh)


def _encode_crop_params(left: float, top: float, right: float, bottom: float, ratio_d: int, ratio_n: int) -> str:
    """Encode Darktable `crop` modversion=1 (24 bytes)."""
    return struct.pack("<ffffii", left, top, right, bottom, int(ratio_d), int(ratio_n)).hex()


def _encode_vignette_params(
    falloff_ev: float,
    subject_bbox: list[float] | None = None,
    feather: float = 0.35,
) -> str:
    """
    Encode Darktable `vignette` modversion=4 (52 bytes) locked to the subject's normalized `[x1, y1, x2, y2]` center.
    Creates a feathered cinematic falloff that draws focus to the subject without halos.
    """
    cx_off, cy_off = 0.0, 0.0
    scale_pct = 70.0
    if subject_bbox and len(subject_bbox) == 4:
        x1, y1, x2, y2 = [float(v) for v in subject_bbox]
        cx_off = max(-0.45, min(0.45, ((x1 + x2) * 0.5) - 0.5))
        cy_off = max(-0.45, min(0.45, ((y1 + y2) * 0.5) - 0.5))
        span = max(0.20, min(0.95, max(x2 - x1, y2 - y1) * 1.45))
        scale_pct = round(span * 100.0, 1)

    falloff_pct = round(max(25.0, min(85.0, float(feather) * 140.0)), 1)
    return struct.pack(
        "<ffffffffffiii",
        scale_pct,
        falloff_pct,
        float(falloff_ev),
        0.0,
        cx_off,
        cy_off,
        1.0,
        0.0,
        0.0,
        1.0,
        1,
        0,
        0,
    ).hex()


def build_xmp_xml(
    record: dict[str, Any],
    crop_preset: str | None = None,
    exposure_ev: float | None = None,
    enable_subject_mask: bool | None = None,
    auto_center_crop: bool = True,
) -> str:
    """Build a complete Darktable 5.6+ XMP sidecar string using AI vision decisions + EXIF."""
    category = str(record.get("category") or "general").strip().strip("/")
    preset = CATEGORY_PRESETS.get(category, CATEGORY_PRESETS["general"])

    base_ev = float(exposure_ev if exposure_ev is not None else record.get("exposure_ev", preset["exposure_ev"]))
    mask_lift = float(record.get("mask_exposure_lift") or 0.0)
    ev = base_ev + (mask_lift * 0.5)

    hi_recovery = float(record.get("highlight_recovery", 0.45))
    shadow_lift = float(record.get("shadow_lift", preset["shadow_lift"]))
    vibrance = float(record.get("vibrance", preset["vibrance"]))
    sharpen_amt = float(record.get("sharpen_amount") if record.get("sharpen_amount") is not None else preset["clarity"])

    iso_val = int(record.get("iso") or 0)
    default_denoise = min(1.0, max(0.15, iso_val / 6400.0)) if iso_val else 0.20
    denoise_lvl = float(record.get("denoise_level") if record.get("denoise_level") is not None else default_denoise)

    crop_name = crop_preset or record.get("crop_preset") or "original"
    mask_on = bool(
        enable_subject_mask if enable_subject_mask is not None else record.get("enable_subject_mask", True)
    )
    bg_darken = float(record.get("mask_bg_darken_ev") if record.get("mask_bg_darken_ev") is not None else preset["bg_darken_ev"])
    vignette_ev = bg_darken if mask_on else 0.0
    feather = float(record.get("mask_feather") or 0.35)
    subject_bbox = record.get("subject_bbox")

    crop_box = compute_crop_box(
        crop_preset=crop_name,
        subject_bbox=subject_bbox,
        auto_center_subject=auto_center_crop,
    )

    history: list[dict[str, Any]] = [
        {
            "num": 0,
            "operation": "highlights",
            "enabled": 1,
            "modversion": 4,
            "params": _encode_highlights_params(hi_recovery),
            "blendop_params": DEFAULT_BLENDOP,
        },
        {
            "num": 1,
            "operation": "exposure",
            "enabled": 1,
            "modversion": 6,
            "params": _encode_exposure_params(ev),
            "blendop_params": DEFAULT_BLENDOP,
        },
        {
            "num": 2,
            "operation": "filmicrgb",
            "enabled": 1,
            "modversion": 6,
            "params": DEFAULT_FILMICRGB_GZ,
            "blendop_params": DEFAULT_BLENDOP,
        },
        {
            "num": 3,
            "operation": "colorbalancergb",
            "enabled": 1,
            "modversion": 5,
            "params": _encode_colorbalancergb_params(vibrance, shadow_lift=shadow_lift),
            "blendop_params": DEFAULT_BLENDOP,
        },
        {
            "num": 4,
            "operation": "diffuse",
            "enabled": 1,
            "modversion": 2,
            "params": _encode_diffuse_params(sharpen_amt),
            "blendop_params": DEFAULT_BLENDOP,
        },
        {
            "num": 5,
            "operation": "bilat",
            "enabled": 1,
            "modversion": 3,
            "params": _encode_bilat_params(preset["clarity"]),
            "blendop_params": BLENDOFF_MULTIPLY_SAFE,
        },
    ]

    lens_model = str(record.get("lens_model") or "").strip()
    camera_model = str(record.get("camera_model") or "").strip()
    if lens_model:
        history.append(
            {
                "num": len(history),
                "operation": "lens",
                "enabled": 1,
                "modversion": 10,
                "params": _encode_lens_params(
                    camera_model=camera_model,
                    lens_model=lens_model,
                    focal_mm=float(record.get("focal_length_mm") or 50.0),
                    aperture=float(record.get("aperture") or 5.6),
                ),
                "blendop_params": DEFAULT_BLENDOP,
            }
        )

    if vignette_ev < -0.01:
        history.append(
            {
                "num": len(history),
                "operation": "vignette",
                "enabled": 1,
                "modversion": 4,
                "params": _encode_vignette_params(vignette_ev, subject_bbox=subject_bbox, feather=feather),
                "blendop_params": DEFAULT_BLENDOP,
            }
        )

    if crop_name != "original":
        history.append(
            {
                "num": len(history),
                "operation": "crop",
                "enabled": 1,
                "modversion": 1,
                "params": _encode_crop_params(*crop_box),
                "blendop_params": DEFAULT_BLENDOP,
            }
        )

    li_blocks = "\n".join(
        f"""     <rdf:li
      darktable:num="{item['num']}"
      darktable:operation="{item['operation']}"
      darktable:enabled="{item['enabled']}"
      darktable:modversion="{item['modversion']}"
      darktable:params="{item['params']}"
      darktable:multi_name=""
      darktable:multi_priority="0"
      darktable:blendop_version="13"
      darktable:blendop_params="{item['blendop_params']}"/>"""
        for item in history
    )

    derived_from = escape(str(record.get("filename") or ""))
    rating = int(record.get("rating_1_10") or (8 if record.get("keep") else 2))
    xmp_rating = max(1, min(5, (rating + 1) // 2))
    bbox_str = ",".join(str(v) for v in subject_bbox) if subject_bbox else ""

    return f"""<?xml version="1.0" encoding="UTF-8"?>
<x:xmpmeta xmlns:x="adobe:ns:meta/" x:xmptk="XMP Core 4.4.0-Exiv2">
 <rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#">
  <rdf:Description rdf:about=""
    xmlns:exif="http://ns.adobe.com/exif/1.0/"
    xmlns:xmp="http://ns.adobe.com/xap/1.0/"
    xmlns:xmpMM="http://ns.adobe.com/xap/1.0/mm/"
    xmlns:darktable="http://darktable.sf.net/"
    xmlns:darkroomai="https://github.com/darkroom-ai/ns/1.0/"
   xmp:Rating="{xmp_rating}"
   xmpMM:DerivedFrom="{derived_from}"
   darktable:xmp_version="5"
   darktable:raw_params="0"
   darktable:auto_presets_applied="1"
   darktable:history_end="{len(history)}"
   darktable:iop_order_version="5"
   darkroomai:category="{escape(category)}"
   darkroomai:species="{escape(str(record.get('species_or_subject') or ''))}"
   darkroomai:crop_preset="{escape(crop_name)}"
   darkroomai:subject_bbox="{escape(bbox_str)}"
   darkroomai:exposure_ev="{ev:.2f}"
   darkroomai:highlight_recovery="{hi_recovery:.2f}"
   darkroomai:shadow_lift="{shadow_lift:.2f}"
   darkroomai:denoise_level="{denoise_lvl:.2f}"
   darkroomai:subject_mask="{str(mask_on).lower()}">
   <darktable:history>
    <rdf:Seq>
{li_blocks}
    </rdf:Seq>
   </darktable:history>
  </rdf:Description>
 </rdf:RDF>
</x:xmpmeta>
"""


def generate_xmps_for_shoot(
    target_dir: Path | str,
    crop_preset: str | None = None,
    exposure_ev: float | None = None,
    enable_subject_mask: bool | None = None,
    auto_center_crop: bool = True,
    only_kept: bool = True,
) -> list[Path]:
    """Merge `ai_decisions.json`, write `.xmp` sidecars into `.darkroom_work/xmp/`, and update manifest."""
    merge_ai_decisions(target_dir)
    paths = get_shoot_paths(target_dir)
    paths["xmp_dir"].mkdir(parents=True, exist_ok=True)
    manifest = load_manifest(paths["manifest_path"])

    written: list[Path] = []
    for rec in manifest.get("records", []):
        if only_kept and not rec.get("keep"):
            continue
        xmp_xml = build_xmp_xml(
            rec,
            crop_preset=crop_preset,
            exposure_ev=exposure_ev,
            enable_subject_mask=enable_subject_mask,
            auto_center_crop=auto_center_crop,
        )
        xmp_path = paths["xmp_dir"] / f"{rec['stem']}.xmp"
        xmp_path.write_text(xmp_xml, encoding="utf-8")
        rec["xmp_path"] = str(xmp_path)
        written.append(xmp_path)

    save_manifest(paths["manifest_path"], manifest)
    return written
