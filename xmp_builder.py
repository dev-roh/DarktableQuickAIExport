"""Programmatic Darktable 5.6+ XMP sidecar generator (lens correction, tone/color, subject mask, crop)."""

from __future__ import annotations

import base64
import struct
import zlib
from pathlib import Path
from typing import Any
from xml.sax.saxutils import escape

from triage import get_shoot_paths, load_manifest, save_manifest

# Default Darktable 5.6.2 normal blendop (blendop_version="13")
DEFAULT_BLENDOP = "gz08eJxjYGBgYAFiCQYYOOHEgAZY0QWAgBGLGANDgz0Ej1Q+dlAx68oBEMbFxwX+AwGIBgCbGCeh"
BLENDOFF_MULTIPLY_SAFE = "gz10eJxjYGBgYAJiCQYYOOHEgAZY0QWAgBGLGANDgz0Ej1Q+dcF/IADRAG2yHQc="

# Baseline filmicrgb modversion="6" (116 bytes) from Darktable 5.6.2 Sony profile
DEFAULT_FILMICRGB_GZ = (
    "gz02eJybNXOyIwPDggP//9c7MICBA5A+4QTBEDALqEZ/WYUNSEyWzcKB67qyzb//++3//39/"
    "ECR/9oyPHTOQZgFiRqgeRiQ2DDBBaQBDqRgG"
)

# Baseline colorbalancergb modversion="5" (132 bytes, 33 little-endian floats)
_BASE_COLORBALANCE_FLOATS = [
    0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
    1.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.10, 0.0, 0.0, 0.0, 0.0,
    0.0, 0.0, 0.0, 0.0, 0.1845, 0.20, 0.1845, 0.0, 0.0,
]

# Category tuning presets (vibrance, clarity/bilat detail, default exposure EV, subject vignette strength)
CATEGORY_PRESETS: dict[str, dict[str, Any]] = {
    "Birds": {"vibrance": 0.12, "clarity": 0.18, "exposure_ev": 0.25, "vignette_ev": -0.35},
    "Mammals_Wildlife": {"vibrance": 0.10, "clarity": 0.16, "exposure_ev": 0.25, "vignette_ev": -0.35},
    "Landscape_Habitat": {"vibrance": 0.12, "clarity": 0.20, "exposure_ev": 0.20, "vignette_ev": 0.0},
    "Macro_Detail": {"vibrance": 0.11, "clarity": 0.18, "exposure_ev": 0.20, "vignette_ev": -0.30},
    "People_Field": {"vibrance": 0.06, "clarity": 0.08, "exposure_ev": 0.30, "vignette_ev": -0.20},
    "General": {"vibrance": 0.08, "clarity": 0.12, "exposure_ev": 0.25, "vignette_ev": 0.0},
    "Needs_Review": {"vibrance": 0.08, "clarity": 0.12, "exposure_ev": 0.25, "vignette_ev": 0.0},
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


def _encode_exposure_params(exposure_ev: float) -> str:
    """Encode Darktable `exposure` modversion=6 (24 bytes: mode, black, exposure, pct, target, comp_bias)."""
    packed = struct.pack("<iffffi", 0, -0.000244140625, float(exposure_ev), 50.0, -4.0, 0)
    return packed.hex()


def _encode_colorbalancergb_params(vibrance: float) -> str:
    """Encode Darktable `colorbalancergb` modversion=5 (132 bytes) with tuned global vibrance."""
    floats = list(_BASE_COLORBALANCE_FLOATS)
    floats[19] = float(vibrance)
    return _encode_dt_gz(struct.pack("<33f", *floats))


def _encode_bilat_params(strength: float) -> str:
    """Encode Darktable `bilat` (local contrast) modversion=3 (20 bytes)."""
    packed = struct.pack("<iffff", 1, 0.5, 0.5, float(strength), 0.5)
    return packed.hex()


def _encode_lens_params(camera_model: str, lens_model: str, focal_mm: float, aperture: float) -> str:
    """
    Encode Darktable `lens` modversion=10 (356 bytes) using EXIF camera and lens metadata.
    """
    header = struct.pack(
        "<iiifffffi",
        0,                  # method: LENS_CORRECTION_METHOD_LENSFUN
        7,                  # modify_flags: distortion + TCA + vignetting
        0,                  # inverse
        1.0,                # scale
        float(focal_mm or 50.0),
        float(aperture or 5.6),
        10.0,               # focus distance
        1.0,                # crop factor fallback
        1,                  # target_geom: rectilinear
    )
    cam_bytes = camera_model.encode("utf-8", errors="ignore")[:127].ljust(128, b"\x00")
    lens_bytes = lens_model.encode("utf-8", errors="ignore")[:127].ljust(128, b"\x00")
    # Remaining 64 bytes: 7 floats of 1.0, int 1, 1 float 1.0, and trailing options/padding
    tail = struct.pack("<7fi7f", 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1, 1.0, 0.0, 0.5, 0.5, 0.0, 0.0, 0.0)
    raw = (header + cam_bytes + lens_bytes + tail)[:356].ljust(356, b"\x00")
    return _encode_dt_gz(raw)


def compute_crop_box(
    crop_preset: str = "original",
    subject_bbox: list[float] | None = None,
    auto_center_subject: bool = False,
    img_aspect: float = 1.5,
) -> tuple[float, float, float, float, int, int]:
    """
    Compute normalized crop bounds `(left, top, right, bottom, ratio_d, ratio_n)`.

    Supports presets `original`, `3:2`, `16:9`, `4:5`, `1:1` and optional subject-centered framing.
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
    """Encode Darktable `crop` modversion=1 (24 bytes: left, top, right, bottom, ratio_d, ratio_n)."""
    return struct.pack("<ffffii", left, top, right, bottom, int(ratio_d), int(ratio_n)).hex()


def _encode_vignette_params(falloff_ev: float) -> str:
    """
    Encode Darktable `vignette` modversion=4 (52 bytes) for subtle subject-pop periphery darkening.
    """
    # scale=75%, falloff_scale=50%, brightness=falloff_ev (-0.35), saturation=0, center=(0,0), autoratio=1, wh_ratio=1, dither=0, shape=1, invert=0
    return struct.pack(
        "<ffffffffffiii",
        75.0,
        50.0,
        float(falloff_ev),
        0.0,
        0.0,
        0.0,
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
    auto_center_crop: bool = False,
) -> str:
    """Build a complete Darktable 5.6+ XMP sidecar string for a manifest record."""
    category = record.get("category") or "General"
    preset = CATEGORY_PRESETS.get(category, CATEGORY_PRESETS["General"])

    ev = float(exposure_ev if exposure_ev is not None else record.get("exposure_ev", preset["exposure_ev"]))
    crop_name = crop_preset or record.get("crop_preset") or "original"
    mask_on = bool(
        enable_subject_mask if enable_subject_mask is not None else record.get("enable_subject_mask", True)
    )
    vignette_ev = float(preset["vignette_ev"]) if mask_on else 0.0

    crop_box = compute_crop_box(
        crop_preset=crop_name,
        subject_bbox=record.get("subject_bbox"),
        auto_center_subject=auto_center_crop,
    )

    history: list[dict[str, Any]] = [
        {
            "num": 0,
            "operation": "exposure",
            "enabled": 1,
            "modversion": 6,
            "params": _encode_exposure_params(ev),
            "blendop_params": DEFAULT_BLENDOP,
        },
        {
            "num": 1,
            "operation": "filmicrgb",
            "enabled": 1,
            "modversion": 6,
            "params": DEFAULT_FILMICRGB_GZ,
            "blendop_params": DEFAULT_BLENDOP,
        },
        {
            "num": 2,
            "operation": "colorbalancergb",
            "enabled": 1,
            "modversion": 5,
            "params": _encode_colorbalancergb_params(preset["vibrance"]),
            "blendop_params": DEFAULT_BLENDOP,
        },
        {
            "num": 3,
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
                "params": _encode_vignette_params(vignette_ev),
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
    iso_val = int(record.get("iso") or 0)
    denoise_note = "high_iso" if iso_val >= 1600 else "base_iso"

    return f"""<?xml version="1.0" encoding="UTF-8"?>
<x:xmpmeta xmlns:x="adobe:ns:meta/" x:xmptk="XMP Core 4.4.0-Exiv2">
 <rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#">
  <rdf:Description rdf:about=""
    xmlns:exif="http://ns.adobe.com/exif/1.0/"
    xmlns:xmp="http://ns.adobe.com/xap/1.0/"
    xmlns:xmpMM="http://ns.adobe.com/xap/1.0/mm/"
    xmlns:darktable="http://darktable.sf.net/"
    xmlns:darkroomai="https://github.com/darkroom-ai/ns/1.0/"
   xmp:Rating="{3 if record.get('keep') else 1}"
   xmpMM:DerivedFrom="{derived_from}"
   darktable:xmp_version="5"
   darktable:raw_params="0"
   darktable:auto_presets_applied="1"
   darktable:history_end="{len(history)}"
   darktable:iop_order_version="5"
   darkroomai:category="{escape(category)}"
   darkroomai:crop_preset="{escape(crop_name)}"
   darkroomai:exposure_ev="{ev:.2f}"
   darkroomai:subject_mask="{str(mask_on).lower()}"
   darkroomai:denoise_profile="{denoise_note}">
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
    auto_center_crop: bool = False,
    only_kept: bool = True,
) -> list[Path]:
    """Write `.xmp` sidecar files into `<TARGET_DIR>/.darkroom_work/xmp/` and update manifest."""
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
