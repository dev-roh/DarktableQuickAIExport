"""Streamlit darkroom AI review, preview, override, and export workbench."""

from __future__ import annotations

import argparse
from pathlib import Path

import streamlit as st

from blender_vse import run_blender_vse
from classifier import CATEGORIES, apply_review_overrides, classify_manifest, merge_ai_decisions
from dt_runner import MAX_SAFE_WORKERS, export_shoot, render_previews
from triage import get_shoot_paths, load_manifest, run_triage

st.set_page_config(page_title="Darkroom AI", layout="wide")


def _parse_cli_target() -> str:
    """Read optional `--target` passed after `--` from `cli.py ui` or `--stage render`."""
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--target", default="")
    known, _ = parser.parse_known_args()
    return known.target


def main() -> None:
    st.title("Darkroom AI — AI-Assisted Non-Destructive Shoot Workbench")

    default_target = _parse_cli_target()
    with st.sidebar:
        st.header("Shoot Directory")
        target_str = st.text_input("Target RAW Folder", value=default_target, placeholder=r"D:\Photos\Debrigarh_RAW")
        if not target_str:
            st.info("Enter a shoot RAW directory path to begin.")
            return

        target_dir = Path(target_str).resolve()
        if not target_dir.exists():
            st.error(f"Directory not found: {target_dir}")
            return

        st.divider()
        st.subheader("Stage A: Fast Triage (0 Tokens)")
        min_sharp = st.slider("Min Subject Acutance", 10.0, 200.0, 45.0, 5.0)
        burst_cutoff = st.slider("Burst-Relative Cutoff", 0.40, 0.95, 0.70, 0.05)
        burst_gap = st.slider("Burst Gap (seconds)", 0.5, 6.0, 2.5, 0.5)
        top_n = st.number_input("Top-N per Burst", min_value=1, max_value=10, value=3)
        if st.button("Run Stage A Triage & Build 3x3 Grids", use_container_width=True):
            with st.spinner("Streaming embedded EXIF thumbs & building 3x3 grids..."):
                run_triage(
                    target_dir,
                    burst_gap_seconds=burst_gap,
                    top_n=int(top_n),
                    min_sharpness=min_sharp,
                    burst_rel_cutoff=burst_cutoff,
                )
            st.success("Stage A triage & 3x3 grids complete.")

        if st.button("Sync AI Decisions / Heuristic Fallback", use_container_width=True):
            merge_ai_decisions(target_dir)
            classify_manifest(target_dir)
            st.success("Merged AI decisions & updated classifications.")

        st.divider()
        st.subheader("Stage B: Render Previews & Final Export")
        workers = st.slider("Darktable Workers (6 GB VRAM Cap)", 1, MAX_SAFE_WORKERS, MAX_SAFE_WORKERS)
        if st.button("Render 1280px Previews", use_container_width=True):
            with st.spinner("Rendering previews via darktable-cli..."):
                res = render_previews(target_dir, workers=int(workers), overwrite=True)
            st.success(f"Previews: {res['exported']} rendered | {res['failed']} failed")

        max_edge = st.selectbox(
            "Final Export Max Edge",
            [2048, 3840, 0],
            format_func=lambda v: "Full Resolution" if v == 0 else f"{v}px",
        )
        overwrite = st.checkbox("Overwrite existing exports", value=False)
        if st.button("Export Final JPEGs", type="primary", use_container_width=True):
            with st.spinner("Exporting sRGB JPEGs via darktable-cli..."):
                res = export_shoot(target_dir, max_edge=int(max_edge), workers=int(workers), overwrite=overwrite)
            st.success(f"Exported: {res['exported']} | Skipped: {res['skipped']} | Failed: {res['failed']}")

        st.divider()
        st.subheader("Optional Blender VSE")
        render_mp4 = st.checkbox("Render MP4 (requires Blender)", value=False)
        if st.button("Generate VSE Recap", use_container_width=True):
            with st.spinner("Building Blender VSE story..."):
                v_res = run_blender_vse(target_dir, render=render_mp4)
            st.info(f"Script written: {v_res['script_path']}")

    paths = get_shoot_paths(target_dir)
    manifest = load_manifest(paths["manifest_path"])
    records = manifest.get("records", [])

    if not records:
        st.warning("No `triage_manifest.json` found yet. Run Stage A Triage in the sidebar or `cli.py --stage triage .`.")
        return

    summary = manifest.get("summary", {})
    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Total RAWs", summary.get("total", len(records)))
    c2.metric("Top-3 Kept", summary.get("keep", sum(1 for r in records if r.get("keep"))))
    c3.metric("Rejected Blur", summary.get("rejected_blur", 0))
    c4.metric("Culled Burst", summary.get("culled_burst", 0))
    c5.metric("AI Reviewed", sum(1 for r in records if r.get("ai_reviewed")))

    if manifest.get("ai_notes"):
        st.info(f"AI Shoot Notes: {manifest['ai_notes']}")

    tab_previews, tab_grids, tab_inspect, tab_exports = st.tabs(
        ["Rendered Previews", "3x3 Triage Grids", "Frame Inspector & Overrides", "Final Exports"]
    )

    with tab_previews:
        previews = [
            r for r in records if r.get("keep") and r.get("preview_path") and Path(r["preview_path"]).exists()
        ]
        if not previews:
            st.info("No rendered previews yet. Run `cli.py --stage render .` or click **Render 1280px Previews**.")
        else:
            cols = st.columns(3)
            for idx, rec in enumerate(previews):
                with cols[idx % 3]:
                    st.image(rec["preview_path"], use_container_width=True)
                    species = rec.get("species_or_subject") or rec.get("category")
                    st.caption(
                        f"**{rec['stem']}** | `{rec.get('category')}` | {species} | "
                        f"Rating: `{rec.get('rating_1_10', '-')}/10` | EV `{rec.get('exposure_ev', 0.25):+.2f}`"
                    )
                    if rec.get("notes"):
                        st.caption(rec["notes"])

    with tab_grids:
        grids = [Path(p) for p in manifest.get("grids", manifest.get("contact_sheets", [])) if Path(p).exists()]
        if not grids:
            st.info("No 3x3 triage grids found in `.darkroom_work/grids/`.")
        else:
            for grid in grids:
                st.image(str(grid), caption=grid.name, use_container_width=True)

    with tab_inspect:
        f1, f2 = st.columns(2)
        status_options = sorted({r.get("triage_status", "Keep") for r in records})
        status_filter = f1.multiselect("Triage Status", status_options, default=["Keep"] if "Keep" in status_options else status_options)
        cat_options = sorted({r.get("category", "needs_review") for r in records})
        cat_filter = f2.multiselect("Category", cat_options, default=cat_options)

        filtered = [
            r for r in records
            if r.get("triage_status") in status_filter and r.get("category", "needs_review") in cat_filter
        ]
        st.caption(f"Showing {len(filtered)} of {len(records)} frames")

        for rec in filtered[:40]:
            col_img, col_meta, col_ctrl = st.columns([2, 2, 2])
            display_img = rec.get("preview_path") if rec.get("preview_path") and Path(rec["preview_path"]).exists() else rec.get("thumb_path", "")
            if display_img and Path(display_img).exists():
                col_img.image(display_img, use_container_width=True)

            col_meta.markdown(
                f"**{rec['filename']}**  \n"
                f"Status: `{rec.get('triage_status')}` | Burst: `{rec.get('burst_id') or '-'}` (Rank {rec.get('burst_rank') or '-'})  \n"
                f"Rating: `{rec.get('rating_1_10', '-')}/10` | Sharpness: `{rec.get('subject_sharpness')}`  \n"
                f"Subject BBox: `{rec.get('subject_bbox')}`  \n"
                f"Lens: `{rec.get('lens_model') or 'Unknown'}` | `{rec.get('focal_length_mm') or '?'}mm` | `f/{rec.get('aperture') or '?'}` | `ISO {rec.get('iso') or '?'}`"
            )
            if rec.get("notes"):
                col_meta.caption(f"AI Note: {rec['notes']}")

            with col_ctrl:
                keep_val = st.checkbox("Keep", value=bool(rec.get("keep")), key=f"keep_{rec['stem']}")
                cat_choices = CATEGORIES if rec.get("category") in CATEGORIES else CATEGORIES + [rec.get("category", "needs_review")]
                cat_idx = cat_choices.index(rec.get("category", "needs_review"))
                cat_val = st.selectbox("Category", cat_choices, index=cat_idx, key=f"cat_{rec['stem']}")
                crops = ["original", "3:2", "16:9", "4:5", "1:1"]
                crop_idx = crops.index(rec.get("crop_preset", "original")) if rec.get("crop_preset") in crops else 0
                crop_val = st.selectbox("Crop", crops, index=crop_idx, key=f"crop_{rec['stem']}")
                ev_val = st.number_input("Exposure EV", -3.0, 3.0, float(rec.get("exposure_ev", 0.25)), 0.05, key=f"ev_{rec['stem']}")
                hi_val = st.slider("Highlight Recovery", 0.0, 1.0, float(rec.get("highlight_recovery", 0.45)), 0.05, key=f"hi_{rec['stem']}")
                sh_val = st.slider("Shadow Lift", -0.15, 0.30, float(rec.get("shadow_lift", 0.05)), 0.02, key=f"sh_{rec['stem']}")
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
                                "highlight_recovery": hi_val,
                                "shadow_lift": sh_val,
                                "enable_subject_mask": mask_val,
                            }
                        },
                    )
                    st.success(f"Saved override for {rec['stem']}")
            st.divider()

    with tab_exports:
        exported = sorted(
            p for p in (paths["exports_dir"].rglob("*.jpg") if paths["exports_dir"].exists() else [])
            if "video" not in p.parts
        )
        if not exported:
            st.info("No final JPEGs exported yet. Click **Export Final JPEGs** in the sidebar or run `cli.py --stage export .`.")
        else:
            cols = st.columns(3)
            for idx, jpg in enumerate(exported[:48]):
                rel_label = jpg.relative_to(paths["exports_dir"]).as_posix()
                cols[idx % 3].image(str(jpg), caption=rel_label, use_container_width=True)


if __name__ == "__main__":
    main()
