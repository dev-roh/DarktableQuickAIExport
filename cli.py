"""Modular CLI entrypoint for Darkroom AI (`--stage triage|render|export` and subcommands)."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

from blender_vse import run_blender_vse
from classifier import classify_manifest, merge_ai_decisions
from dt_runner import MAX_SAFE_WORKERS, export_shoot, render_previews
from triage import run_triage

SUBCOMMANDS = {"run", "triage", "classify", "export", "video", "ui"}


def _add_triage_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--min-sharpness", type=float, default=45.0, help="Subject-ROI blur threshold (default: 45.0)")
    parser.add_argument("--burst-gap", type=float, default=2.5, help="Max seconds between frames in a burst (default: 2.5)")
    parser.add_argument("--top-n", type=int, default=3, help="Keep top-N sharpest frames per burst (default: 3)")
    parser.add_argument("--burst-rel-cutoff", type=float, default=0.70, help="Min fraction of burst max sharpness (default: 0.70)")
    parser.add_argument("--recursive", action="store_true", help="Scan subdirectories for RAW files")


def _add_classify_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--confidence", type=float, default=0.60, help="Heuristic confidence threshold (default: 0.60)")
    parser.add_argument("--sheet-size", type=int, default=512, help="Grid tile size in px (default: 512)")


def _add_export_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--max-edge", type=int, default=2048, help="Max JPEG long edge in px; 0 = full resolution (default: 2048)")
    parser.add_argument("--quality", type=int, default=95, help="JPEG export quality (default: 95)")
    parser.add_argument("--workers", type=int, default=MAX_SAFE_WORKERS, help="Parallel darktable-cli workers, capped at 2 (default: 2)")
    parser.add_argument("--crop", choices=["original", "3:2", "16:9", "4:5", "1:1"], default=None, help="Override crop aspect ratio preset")
    parser.add_argument("--ev", type=float, default=None, help="Override baseline exposure EV compensation")
    parser.add_argument("--no-auto-center-crop", action="store_true", help="Disable subject-bbox centering when cropping")
    parser.add_argument("--no-mask", action="store_true", help="Disable feathered subject/background vignette mask")
    parser.add_argument("--overwrite", action="store_true", help="Overwrite existing exported JPEGs")
    parser.add_argument("--darktable-cli", default=None, help="Optional explicit path to darktable-cli executable")


def _launch_streamlit(target_dir: Path | None) -> int:
    """Launch the Streamlit review & export UI pointed at `target_dir`."""
    app_path = Path(__file__).resolve().parent / "app.py"
    cmd = [sys.executable, "-m", "streamlit", "run", str(app_path)]
    if target_dir is not None:
        cmd.extend(["--", "--target", str(Path(target_dir).resolve())])
    return subprocess.call(cmd)


def _run_stage_mode(raw_args: list[str]) -> int:
    """Handle `cli.py --stage {triage,render,export} <target_dir>` invocations cleanly."""
    parser = argparse.ArgumentParser(prog="cli.py --stage", description="Two-stage Darkroom AI workflow")
    parser.add_argument("--stage", required=True, choices=["triage", "render", "export"], help="Pipeline stage to execute")
    parser.add_argument("target_dir", type=Path, nargs="?", default=Path("."), help="Target RAW directory (default: .)")
    _add_triage_args(parser)
    _add_classify_args(parser)
    _add_export_args(parser)
    parser.add_argument("--preview-edge", type=int, default=1280, help="Preview long edge for --stage render (default: 1280)")
    parser.add_argument("--no-ui", action="store_true", help="Do not launch Streamlit after --stage render")

    args = parser.parse_args(raw_args)

    if args.stage == "triage":
        triage_res = run_triage(
            args.target_dir,
            burst_gap_seconds=args.burst_gap,
            top_n=args.top_n,
            min_sharpness=args.min_sharpness,
            burst_rel_cutoff=args.burst_rel_cutoff,
            recursive=args.recursive,
            build_grids=True,
        )
        print(
            json.dumps(
                {
                    "stage": "triage",
                    "target_dir": str(Path(args.target_dir).resolve()),
                    "summary": triage_res["summary"],
                    "grids": triage_res.get("grids", []),
                },
                indent=2,
            )
        )
        return 0

    if args.stage == "render":
        merge_ai_decisions(args.target_dir)
        render_res = render_previews(
            args.target_dir,
            max_edge=args.preview_edge,
            workers=args.workers,
            overwrite=True,
            darktable_cli_path=args.darktable_cli,
            crop_preset=args.crop,
            exposure_ev=args.ev,
            enable_subject_mask=False if args.no_mask else None,
            auto_center_crop=not args.no_auto_center_crop,
        )
        print(
            json.dumps(
                {"stage": "render", **{k: v for k, v in render_res.items() if k != "results"}},
                indent=2,
            )
        )
        if render_res["failed"] > 0:
            return 1
        if not args.no_ui:
            return _launch_streamlit(args.target_dir)
        return 0

    if args.stage == "export":
        export_res = export_shoot(
            args.target_dir,
            max_edge=args.max_edge,
            jpeg_quality=args.quality,
            workers=args.workers,
            overwrite=args.overwrite,
            darktable_cli_path=args.darktable_cli,
            crop_preset=args.crop,
            exposure_ev=args.ev,
            enable_subject_mask=False if args.no_mask else None,
            auto_center_crop=not args.no_auto_center_crop,
        )
        print(
            json.dumps(
                {"stage": "export", **{k: v for k, v in export_res.items() if k != "results"}},
                indent=2,
            )
        )
        return 0 if export_res["failed"] == 0 else 1

    return 1


def build_parser() -> argparse.ArgumentParser:
    """Construct the argparse parser supporting `--stage`, direct paths, and subcommands."""
    parser = argparse.ArgumentParser(
        prog="cli.py",
        description=(
            "Darkroom AI — two-stage non-destructive RAW triage, AI vision XMP generation, "
            "Darktable CLI preview/export, and Streamlit/Blender workflow.\n\n"
            "Stage usage (from any RAW folder):\n"
            '  python cli.py --stage triage .\n'
            '  python cli.py --stage render .\n'
            '  python cli.py --stage export .\n\n'
            "Direct / subcommand usage:\n"
            '  python cli.py "D:\\Photos\\Debrigarh_RAW"\n'
            '  python cli.py ui "D:\\Photos\\Debrigarh_RAW"'
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--stage", choices=["triage", "render", "export"], help="Execute a specific pipeline stage (triage, render, export)")
    sub = parser.add_subparsers(dest="command")

    p_run = sub.add_parser("run", help="Run full pipeline: triage -> classify -> export")
    p_run.add_argument("target_dir", type=Path, help="Target directory containing source RAW files")
    _add_triage_args(p_run)
    _add_classify_args(p_run)
    _add_export_args(p_run)

    p_triage = sub.add_parser("triage", help="Extract embedded thumbs, cull bursts to Top-3, and build 3x3 grids")
    p_triage.add_argument("target_dir", type=Path, help="Target directory containing source RAW files")
    _add_triage_args(p_triage)

    p_classify = sub.add_parser("classify", help="Run heuristic fallback classifier and refresh 3x3 grids")
    p_classify.add_argument("target_dir", type=Path, help="Target directory containing source RAW files")
    _add_classify_args(p_classify)

    p_export = sub.add_parser("export", help="Build Darktable XMP sidecars and export sRGB JPEGs (max 2 workers)")
    p_export.add_argument("target_dir", type=Path, help="Target directory containing source RAW files")
    _add_export_args(p_export)

    p_video = sub.add_parser("video", help="Optional: build Blender VSE route-map/slideshow script and optionally render MP4")
    p_video.add_argument("target_dir", type=Path, help="Target directory containing source RAW files")
    p_video.add_argument("--render", action="store_true", help="Invoke headless Blender to render shoot_recap.mp4")
    p_video.add_argument("--fps", type=int, default=30, help="Output video FPS (default: 30)")
    p_video.add_argument("--slide-seconds", type=float, default=3.0, help="Seconds per photo slide (default: 3.0)")
    p_video.add_argument("--4k", dest="uhd", action="store_true", help="Render at 3840x2160 instead of 1920x1080")
    p_video.add_argument("--blender-path", default=None, help="Optional explicit path to blender executable")

    p_ui = sub.add_parser("ui", help="Launch the Streamlit review & override dashboard")
    p_ui.add_argument("target_dir", type=Path, nargs="?", default=None, help="Optional target shoot directory")

    return parser


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint."""
    raw_args = list(sys.argv[1:] if argv is None else argv)

    if any(arg == "--stage" or arg.startswith("--stage=") for arg in raw_args):
        return _run_stage_mode(raw_args)

    if raw_args and raw_args[0] not in SUBCOMMANDS and not raw_args[0].startswith("-"):
        raw_args.insert(0, "run")

    parser = build_parser()
    args = parser.parse_args(raw_args)
    if not args.command:
        parser.print_help()
        return 0

    if args.command == "triage":
        res = run_triage(
            args.target_dir,
            burst_gap_seconds=args.burst_gap,
            top_n=args.top_n,
            min_sharpness=args.min_sharpness,
            burst_rel_cutoff=args.burst_rel_cutoff,
            recursive=args.recursive,
        )
        print(json.dumps({"summary": res["summary"], "grids": res.get("grids", [])}, indent=2))
        return 0

    if args.command == "classify":
        res = classify_manifest(
            args.target_dir,
            confidence_threshold=args.confidence,
            sheet_thumb_size=args.sheet_size,
        )
        print(json.dumps({"category_counts": res.get("category_counts", {}), "grids": res.get("grids", [])}, indent=2))
        return 0

    if args.command == "export":
        res = export_shoot(
            args.target_dir,
            max_edge=args.max_edge,
            jpeg_quality=args.quality,
            workers=args.workers,
            overwrite=args.overwrite,
            darktable_cli_path=args.darktable_cli,
            crop_preset=args.crop,
            exposure_ev=args.ev,
            enable_subject_mask=False if args.no_mask else None,
            auto_center_crop=not args.no_auto_center_crop,
        )
        print(json.dumps({k: v for k, v in res.items() if k != "results"}, indent=2))
        return 0 if res["failed"] == 0 else 1

    if args.command == "run":
        triage_res = run_triage(
            args.target_dir,
            burst_gap_seconds=args.burst_gap,
            top_n=args.top_n,
            min_sharpness=args.min_sharpness,
            burst_rel_cutoff=args.burst_rel_cutoff,
            recursive=args.recursive,
        )
        classify_res = classify_manifest(
            args.target_dir,
            confidence_threshold=args.confidence,
            sheet_thumb_size=args.sheet_size,
        )
        export_res = export_shoot(
            args.target_dir,
            max_edge=args.max_edge,
            jpeg_quality=args.quality,
            workers=args.workers,
            overwrite=args.overwrite,
            darktable_cli_path=args.darktable_cli,
            crop_preset=args.crop,
            exposure_ev=args.ev,
            enable_subject_mask=False if args.no_mask else None,
            auto_center_crop=not args.no_auto_center_crop,
        )
        print(
            json.dumps(
                {
                    "triage": triage_res["summary"],
                    "categories": classify_res.get("category_counts", {}),
                    "grids": classify_res.get("grids", []),
                    "export": {k: v for k, v in export_res.items() if k != "results"},
                },
                indent=2,
            )
        )
        return 0 if export_res["failed"] == 0 else 1

    if args.command == "video":
        res_tuple = (3840, 2160) if args.uhd else (1920, 1080)
        res = run_blender_vse(
            args.target_dir,
            render=args.render,
            fps=args.fps,
            slide_seconds=args.slide_seconds,
            resolution=res_tuple,
            blender_path=args.blender_path,
        )
        print(json.dumps(res, indent=2))
        return 0

    if args.command == "ui":
        return _launch_streamlit(args.target_dir)

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
