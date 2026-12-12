"""Bounded 2-worker Darktable CLI preview & export runner with isolated `--configdir` folders."""

from __future__ import annotations

import shutil
import subprocess
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

from triage import get_shoot_paths, load_manifest, save_manifest
from xmp_builder import generate_xmps_for_shoot

MAX_SAFE_WORKERS = 2
DEFAULT_DARKTABLE_PATHS = [
    Path(r"C:\Program Files\darktable\bin\darktable-cli.exe"),
    Path(r"C:\Program Files (x86)\darktable\bin\darktable-cli.exe"),
]


def find_darktable_cli(explicit_path: str | Path | None = None) -> Path:
    """Locate `darktable-cli` on PATH or standard Windows install paths."""
    if explicit_path:
        p = Path(explicit_path)
        if p.exists():
            return p
        raise FileNotFoundError(f"darktable-cli not found at: {p}")

    found = shutil.which("darktable-cli")
    if found:
        return Path(found)

    for candidate in DEFAULT_DARKTABLE_PATHS:
        if candidate.exists():
            return candidate

    raise FileNotFoundError(
        "darktable-cli executable not found. Install Darktable or pass --darktable-cli path."
    )


def prepare_worker_configdir(work_dir: Path, worker_idx: int, jpeg_quality: int = 95) -> Path:
    """
    Create an isolated `--configdir` for a worker and configure JPEG quality in `darktablerc`.
    Prevents SQLite lock collisions and caps concurrent RTX 3060 VRAM allocations.
    """
    cfg_dir = work_dir / f"dt_config_w{worker_idx}"
    cfg_dir.mkdir(parents=True, exist_ok=True)
    rc_path = cfg_dir / "darktablerc"

    desired = {"plugins/imageio/format/jpeg/quality": str(int(jpeg_quality))}
    lines: list[str] = []
    seen: set[str] = set()
    if rc_path.exists():
        for line in rc_path.read_text(encoding="utf-8", errors="ignore").splitlines():
            key = line.split("=", 1)[0].strip() if "=" in line else ""
            if key in desired:
                lines.append(f"{key}={desired[key]}")
                seen.add(key)
            else:
                lines.append(line)
    for key, val in desired.items():
        if key not in seen:
            lines.append(f"{key}={val}")

    rc_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return cfg_dir


def _export_one(
    dt_cli: Path,
    raw_path: Path,
    xmp_path: Path,
    out_jpg: Path,
    cfg_dir: Path,
    max_edge: int,
    overwrite: bool,
) -> dict[str, Any]:
    """Run a single `darktable-cli` render/export into `out_jpg`."""
    out_jpg.parent.mkdir(parents=True, exist_ok=True)
    if out_jpg.exists() and not overwrite:
        return {"raw_path": str(raw_path), "out_jpg": str(out_jpg), "status": "skipped_existing", "returncode": 0}

    cmd = [
        str(dt_cli),
        str(raw_path),
        str(xmp_path),
        out_jpg.as_posix(),
        "--out-ext",
        "jpg",
        "--icc-type",
        "SRGB",
        "--hq",
        "1",
        "--upscale",
        "0",
        "--apply-custom-presets",
        "0",
    ]
    if max_edge > 0:
        cmd.extend(["--width", str(int(max_edge)), "--height", str(int(max_edge))])

    cmd.extend(["--core", "--configdir", str(cfg_dir), "--library", ":memory:"])

    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    ok = proc.returncode == 0 and out_jpg.exists()
    return {
        "raw_path": str(raw_path),
        "out_jpg": str(out_jpg),
        "status": "exported" if ok else "failed",
        "returncode": proc.returncode,
        "stderr": (proc.stderr or "")[-600:],
    }


def _run_darktable_batch(
    target_dir: Path | str,
    output_base_dir: Path,
    manifest_field: str,
    max_edge: int,
    jpeg_quality: int,
    workers: int,
    overwrite: bool,
    darktable_cli_path: str | Path | None,
    crop_preset: str | None,
    exposure_ev: float | None,
    enable_subject_mask: bool | None,
    auto_center_crop: bool,
) -> dict[str, Any]:
    """Generate XMPs and run `darktable-cli` across kept frames using <= 2 workers."""
    dt_cli = find_darktable_cli(darktable_cli_path)
    safe_workers = max(1, min(MAX_SAFE_WORKERS, int(workers)))

    generate_xmps_for_shoot(
        target_dir,
        crop_preset=crop_preset,
        exposure_ev=exposure_ev,
        enable_subject_mask=enable_subject_mask,
        auto_center_crop=auto_center_crop,
        only_kept=True,
    )

    paths = get_shoot_paths(target_dir)
    manifest = load_manifest(paths["manifest_path"])
    records = [r for r in manifest.get("records", []) if r.get("keep")]

    cfg_dirs = [prepare_worker_configdir(paths["work_dir"], i, jpeg_quality=jpeg_quality) for i in range(safe_workers)]

    jobs: list[tuple[dict[str, Any], Path, Path, Path]] = []
    for rec in records:
        category = str(rec.get("category") or "general").strip().strip("/")
        raw_path = Path(rec["raw_path"])
        xmp_path = Path(rec.get("xmp_path") or (paths["xmp_dir"] / f"{rec['stem']}.xmp"))
        out_jpg = output_base_dir / Path(category) / f"{rec['stem']}.jpg"
        jobs.append((rec, raw_path, xmp_path, out_jpg))

    results: list[dict[str, Any]] = []
    if jobs:
        with ThreadPoolExecutor(max_workers=safe_workers) as pool:
            futures = {}
            for idx, (rec, raw_path, xmp_path, out_jpg) in enumerate(jobs):
                cfg = cfg_dirs[idx % safe_workers]
                fut = pool.submit(_export_one, dt_cli, raw_path, xmp_path, out_jpg, cfg, max_edge, overwrite)
                futures[fut] = rec

            for fut in as_completed(futures):
                rec = futures[fut]
                res = fut.result()
                results.append(res)
                if res["status"] in ("exported", "skipped_existing"):
                    rec[manifest_field] = res["out_jpg"]

    save_manifest(paths["manifest_path"], manifest)
    return {
        "total_jobs": len(jobs),
        "exported": sum(1 for r in results if r["status"] == "exported"),
        "skipped": sum(1 for r in results if r["status"] == "skipped_existing"),
        "failed": sum(1 for r in results if r["status"] == "failed"),
        "workers_used": safe_workers,
        "output_dir": str(output_base_dir),
        "results": results,
    }


def render_previews(
    target_dir: Path | str,
    max_edge: int = 1280,
    jpeg_quality: int = 88,
    workers: int = MAX_SAFE_WORKERS,
    overwrite: bool = True,
    darktable_cli_path: str | Path | None = None,
    crop_preset: str | None = None,
    exposure_ev: float | None = None,
    enable_subject_mask: bool | None = None,
    auto_center_crop: bool = True,
) -> dict[str, Any]:
    """
    Stage B render: generate precision XMPs and render fast 1280px review previews
    into `<TARGET_DIR>/.darkroom_work/previews/<Category>/<stem>.jpg`.
    """
    paths = get_shoot_paths(target_dir)
    return _run_darktable_batch(
        target_dir=target_dir,
        output_base_dir=paths["previews_dir"],
        manifest_field="preview_path",
        max_edge=max_edge,
        jpeg_quality=jpeg_quality,
        workers=workers,
        overwrite=overwrite,
        darktable_cli_path=darktable_cli_path,
        crop_preset=crop_preset,
        exposure_ev=exposure_ev,
        enable_subject_mask=enable_subject_mask,
        auto_center_crop=auto_center_crop,
    )


def export_shoot(
    target_dir: Path | str,
    max_edge: int = 2048,
    jpeg_quality: int = 95,
    workers: int = MAX_SAFE_WORKERS,
    overwrite: bool = False,
    darktable_cli_path: str | Path | None = None,
    crop_preset: str | None = None,
    exposure_ev: float | None = None,
    enable_subject_mask: bool | None = None,
    auto_center_crop: bool = True,
) -> dict[str, Any]:
    """
    Stage B/C final export: generate XMP sidecars and export sRGB JPEGs
    into `<TARGET_DIR>/exports/<Category>/<stem>.jpg` (max 2 workers).
    """
    paths = get_shoot_paths(target_dir)
    return _run_darktable_batch(
        target_dir=target_dir,
        output_base_dir=paths["exports_dir"],
        manifest_field="exported_path",
        max_edge=max_edge,
        jpeg_quality=jpeg_quality,
        workers=workers,
        overwrite=overwrite,
        darktable_cli_path=darktable_cli_path,
        crop_preset=crop_preset,
        exposure_ev=exposure_ev,
        enable_subject_mask=enable_subject_mask,
        auto_center_crop=auto_center_crop,
    )
