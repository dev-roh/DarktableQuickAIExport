"""Streamlit darkroom review, override, export, and Blender VSE dashboard."""

from __future__ import annotations

import argparse
from pathlib import Path

import streamlit as st

from blender_vse import run_blender_vse
from classifier import CATEGORIES, apply_review_overrides, classify_manifest
from dt_runner import MAX_SAFE_WORKERS, export_shoot
from triage import get_shoot_paths, load_manifest, run_triage

st.set_page_config(page_title="Darkroom AI", layout="wide")


def _parse_cli_target() -> str:
    """Read optional `--target` passed after `--` from `cli.py ui`."""
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--target", default="")
    known, _ = parser.parse_known_args()
    return known.target


def main() -> None:
    st.title("Darkroom AI — Non-Destructive Shoot Workbench")

    default_target = _parse_cli_target()
    with st.sidebar:
        st.header("Shoot Directory")
        target_str = st.text_input("Target RAW Folder", value=default_target, placeholder=r"D:\Photos\Debrigarh_RAW")
        if not target_str:
            st.info("Enter a shoot RAW directory path to begin.")
            return

        target_dir = Path(target_str)
        if not target_dir.exists():
            st.error(f"Directory not found: {target_dir}")
            return

        st.divider()
        st.subheader("1. Triage & Blur Filter")
        min_sharp = st.slider("Min Subject Sharpness", 10.0, 200.0, 45.0, 5.0)
        burst_gap = st.slider("Burst Gap (seconds)", 0.5, 6.0, 2.5, 0.5)
        top_n = st.number_input("Keep Top-N per Burst", min_value=1, max_value=10, value=3)
        if st.button("Run Triage", use_container_width=True):
            with st.spinner("Streaming embedded EXIF thumbnails..."):
                run_triage(target_dir, burst_gap_seconds=burst_gap, top_n=int(top_n), min_sharpness=min_sharp)
            st.success("Triage complete.")

        if st.button("Classify & Build Contact Sheets", use_container_width=True):
            with st.spinner("Classifying frames and building 512px contact sheets..."):
                classify_manifest(target_dir)
            st.success("Classification & contact sheets updated.")

        st.divider()
        st.subheader("2. Darktable Export (Max 2 Workers)")
        max_edge = st.selectbox("Max Long Edge (px)", [2048, 3840, 0], format_func=lambda v: "Full Resolution" if v == 0 else f"{v}px")
        workers = st.slider("Darktable Workers (6 GB VRAM Cap)", 1, MAX_SAFE_WORKERS, MAX_SAFE_WORKERS)
        overwrite = st.checkbox("Overwrite existing exports", value=False)
        if st.button("Export Kept Frames", type="primary", use_container_width=True):
            with st.spinner("Running darktable-cli..."):
                res = export_shoot(target_dir, max_edge=int(max_edge), workers=int(workers), overwrite=overwrite)
            st.success(f"Exported: {res['exported']} | Skipped: {res['skipped']} | Failed: {res['failed']}")

        st.divider()
        st.subheader("3. Optional Blender VSE")
        render_mp4 = st.checkbox("Render MP4 (requires Blender)", value=False)
        if st.button("Generate VSE Recap", use_container_width=True):
            with st.spinner("Building Blender VSE story..."):
                v_res = run_blender_vse(target_dir, render=render_mp4)
            st.info(f"Script written: {v_res['script_path']}")

    paths = get_shoot_paths(target_dir)
    manifest = load_manifest(paths["manifest_path"])
    records = manifest.get("records", [])

    if not records:
        st.warning("No `triage_manifest.json` found yet. Click **Run Triage** in the sidebar.")
        return

    summary = manifest.get("summary", {})
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total RAWs", summary.get("total", len(records)))
    c2.metric("Kept", summary.get("keep", sum(1 for r in records if r.get("keep"))))
    c3.metric("Rejected Blur", summary.get("rejected_blur", 0))
    c4.metric("Culled Burst", summary.get("culled_burst", 0))

    tab_sheets, tab_inspect, tab_exports = st.tabs(["Contact Sheets", "Frame Inspector & Overrides", "Exports"])

    with tab_sheets:
        sheets = [Path(p) for p in manifest.get("contact_sheets", []) if Path(p).exists()]
        if not sheets:
            st.info("No `Needs_Review` contact sheets generated yet.")
        else:
            for sheet in sheets:
                st.image(str(sheet), caption=sheet.name, use_container_width=True)

    with tab_inspect:
        f1, f2 = st.columns(2)
        status_filter = f1.multiselect(
            "Triage Status",
            ["Keep", "Rejected_Blur", "Culled_Burst"],
            default=["Keep"],
        )
        cat_options = sorted({r.get("category", "Unclassified") for r in records})
        cat_filter = f2.multiselect("Category", cat_options, default=cat_options)

        filtered = [
            r for r in records
            if r.get("triage_status") in status_filter and r.get("category", "Unclassified") in cat_filter
        ]
        st.caption(f"Showing {len(filtered)} of {len(records)} frames")

        for rec in filtered[:40]:
            col_img, col_meta, col_ctrl = st.columns([2, 2, 2])
            thumb_p = Path(rec.get("thumb_path", ""))
            if thumb_p.exists():
                col_img.image(str(thumb_p), use_container_width=True)
            col_meta.markdown(
                f"**{rec['filename']}**  \n"
                f"Status: `{rec.get('triage_status')}` | Burst: `{rec.get('burst_id') or '-'}` (Rank {rec.get('burst_rank') or '-'})  \n"
                f"Subject Sharpness: `{rec.get('subject_sharpness')}` | Luma: `{rec.get('mean_luma')}`  \n"
                f"Lens: `{rec.get('lens_model') or 'Unknown'}` | `{rec.get('focal_length_mm') or '?'}mm` | `f/{rec.get('aperture') or '?'}` | `ISO {rec.get('iso') or '?'}`"
            )
            with col_ctrl:
                keep_val = st.checkbox("Keep", value=bool(rec.get("keep")), key=f"keep_{rec['stem']}")
                cat_idx = CATEGORIES.index(rec["category"]) if rec.get("category") in CATEGORIES else 0
                cat_val = st.selectbox("Category", CATEGORIES, index=cat_idx, key=f"cat_{rec['stem']}")
                crops = ["original", "3:2", "16:9", "4:5", "1:1"]
                crop_idx = crops.index(rec.get("crop_preset", "original")) if rec.get("crop_preset") in crops else 0
                crop_val = st.selectbox("Crop", crops, index=crop_idx, key=f"crop_{rec['stem']}")
                ev_val = st.number_input("Exposure EV", -3.0, 3.0, float(rec.get("exposure_ev", 0.25)), 0.05, key=f"ev_{rec['stem']}")
                mask_val = st.checkbox("Subject Vignette Mask", value=bool(rec.get("enable_subject_mask", True)), key=f"mask_{rec['stem']}")
                if st.button("Save Override", key=f"save_{rec['stem']}"):
                    apply_review_overrides(
                        target_dir,
                        {
                            rec["stem"]: {
                                "keep": keep_val,
                                "category": cat_val,
                                "crop_preset": crop_val,
                                "exposure_ev": ev_val,
                                "enable_subject_mask": mask_val,
                            }
                        },
                    )
                    st.success(f"Saved override for {rec['stem']}")
            st.divider()

    with tab_exports:
        exported = sorted(paths["exports_dir"].rglob("*.jpg")) if paths["exports_dir"].exists() else []
        if not exported:
            st.info("No exported JPEGs yet.")
        else:
            cols = st.columns(3)
            for idx, jpg in enumerate(exported[:36]):
                cols[idx % 3].image(str(jpg), caption=f"{jpg.parent.name}/{jpg.name}", use_container_width=True)


if __name__ == "__main__":
    main()
