"""Streamlit interface for the Parkinson's MRI research prototype."""

from __future__ import annotations

import csv
import hashlib
from html import escape
import inspect
import io
import json
from pathlib import Path
from typing import Any

from src.constants import CONFIDENCE_NOTICE, DISCLAIMER, GRADCAM_NOTICE
from src.inference.predictor import load_model_bundle, predict_subject_images
from src.utils.config import load_config, resolve_path
from src.utils.dependencies import MissingDependencyError, optional_import

st = optional_import("streamlit")

if st is not None:
    @st.cache_resource(show_spinner=False)
    def _cached_model_bundle(checkpoint_path: str, modified_ns: int, file_size: int) -> Any:
        del modified_ns, file_size  # Cache keys invalidate when the checkpoint changes.
        return load_model_bundle(load_config(), checkpoint_path)
else:
    def _cached_model_bundle(checkpoint_path: str, modified_ns: int, file_size: int) -> Any:
        return load_model_bundle(load_config(), checkpoint_path)


def _get_model_bundle(checkpoint_path: str) -> Any:
    path = resolve_path(checkpoint_path)
    stat = path.stat()
    return _cached_model_bundle(str(path), stat.st_mtime_ns, stat.st_size)

MODEL_ORDER = ["custom_cnn", "hybrid_cnn_transformer", "resnet18", "efficientnet_b0"]
MODEL_LABELS = {
    "custom_cnn": "Custom CNN",
    "hybrid_cnn_transformer": "CNN–Transformer",
    "resnet18": "ResNet18",
    "efficientnet_b0": "EfficientNet-B0",
}


def _read_json(path: str | Path) -> dict[str, Any] | list[Any] | None:
    resolved = resolve_path(path)
    if not resolved.exists():
        return None
    with resolved.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def _percent(value: Any) -> str:
    return "N/A" if value is None else f"{float(value):.1%}"


def _dataframe(data: Any) -> None:
    parameters = inspect.signature(st.dataframe).parameters
    if "width" in parameters:
        st.dataframe(data, width="stretch", hide_index=True)
    else:
        st.dataframe(data, use_container_width=True, hide_index=True)


def _style() -> None:
    st.markdown(
        """
        <style>
        :root { --ink:#edf5ff; --muted:#91a5bc; --panel:#101e2d; --line:#294157; --accent:#c65b66; }
        .stApp { background:radial-gradient(ellipse at 55% -16%,#1c3a52 0%,#0c1826 42%,#07111d 100%); color:var(--ink); }
        header[data-testid="stHeader"], header[data-testid="stAppHeader"], [data-testid="stAppToolbar"] { display:none !important; }
        [data-testid="stHeader"] { background:rgba(7,17,29,.86); border-bottom:1px solid rgba(92,126,153,.14); }
        .block-container { max-width:1720px; padding-top:1.15rem; padding-bottom:3rem; }
        section[data-testid="stSidebar"], [data-testid="stSidebarCollapsedControl"] { display:none !important; }
        [data-testid="stMetric"] { background:linear-gradient(145deg,rgba(23,43,62,.96),rgba(13,27,41,.96)); border:1px solid #2b4358; padding:.92rem 1rem; border-radius:1rem; box-shadow:0 8px 26px rgba(0,0,0,.12); }
        [data-testid="stMetricLabel"] { color:#98acc1; font-weight:650; }
        [data-testid="stMetricValue"] { color:#f3f8ff; }
        [data-testid="stTabs"] [role="tablist"] { gap:.35rem; border-bottom:1px solid #294157; padding:.25rem .25rem 0; }
        [data-testid="stTabs"] button { border-radius:.72rem .72rem 0 0; padding:.72rem .95rem; font-weight:650; }
        [data-testid="stTabs"] button[aria-selected="true"] { color:#e58a91; background:rgba(198,91,102,.11); }
        [data-testid="stProgress"] > div > div > div > div { background:linear-gradient(90deg,#a74658,#d3747c); }
        div[data-testid="stAlert"] { border-radius:.85rem; border:1px solid rgba(220,185,94,.22); }
        div[data-testid="stVerticalBlockBorderWrapper"] { background:linear-gradient(145deg,rgba(17,32,48,.92),rgba(11,23,36,.94)); border-color:#2a4055; border-radius:1rem; box-shadow:0 12px 30px rgba(0,0,0,.13); }
        [data-testid="stFileUploaderDropzone"] { background:linear-gradient(135deg,#12283a,#0d1a28); border:1px dashed #426078; border-radius:1rem; }
        [data-testid="stImage"] img { border:1px solid #29445a; border-radius:.8rem; box-shadow:0 10px 32px rgba(0,0,0,.24); }
        [data-testid="stButton"] button, [data-testid="stDownloadButton"] button { border-radius:.72rem; min-height:2.8rem; font-weight:700; border:1px solid #36546a; transition:all 130ms ease; }
        [data-testid="stButton"] button:hover, [data-testid="stDownloadButton"] button:hover { border-color:#c65b66; transform:translateY(-1px); box-shadow:0 8px 22px rgba(198,91,102,.16); }
        [data-testid="stButton"] button[kind="primary"], [data-testid="stDownloadButton"] button[kind="primary"] { background:linear-gradient(110deg,#9f3d50,#c65b66); color:#fff8f8; border:0; }
        [data-testid="stTextInput"] input, [data-testid="stDateInput"] input, [data-testid="stSelectbox"] div[data-baseweb="select"] > div { background:#0b1724; border-color:#2e455a; border-radius:.65rem; }
        [data-testid="stTextInput"] input:focus, [data-testid="stDateInput"] input:focus, [data-testid="stSelectbox"] div[data-baseweb="select"] > div:focus-within { border-color:#c65b66 !important; box-shadow:0 0 0 .12rem rgba(198,91,102,.24) !important; }
        [data-testid="stDataFrame"] { border:1px solid #263c50; border-radius:.8rem; overflow:hidden; }
        .workspace-head { padding:.35rem 0 .95rem; margin:0 0 1.1rem; border-bottom:1px solid #2a4055; }
        .scan-kicker { color:#9db1c6; letter-spacing:.1em; font-size:.68rem; font-weight:700; text-transform:uppercase; }
        .scan-title { margin:.24rem 0 .18rem; font-size:1.85rem; line-height:1.16; font-weight:700; color:#f1f5fa; }
        .scan-subtitle { color:#aebbc9; margin:0; font-size:.9rem; }
        .panel-heading { color:#e1edf8; font-size:1.08rem; font-weight:750; margin:.05rem 0 .6rem; }
        .panel-caption { color:#91a5bc; font-size:.78rem; }
        .workflow-strip { display:flex; flex-wrap:wrap; gap:.45rem; margin:.55rem 0 1.05rem; }
        .workflow-step { display:flex; align-items:center; gap:.45rem; color:#7e94aa; background:#0c1927; border:1px solid #23384b; border-radius:99px; padding:.38rem .7rem; font-size:.73rem; font-weight:650; }
        .workflow-step.active { color:#ffe5e7; background:#351d28; border-color:#9e4a58; }
        .step-number { color:#071821; background:#527083; border-radius:50%; width:1.15rem; height:1.15rem; display:grid; place-items:center; font-size:.65rem; font-weight:800; }
        .workflow-step.active .step-number { background:#c65b66; }
        .medical-footer { margin-top:2rem; padding:.8rem 0 .25rem; border-top:1px solid #263b4f; color:#899bad; font-size:.72rem; line-height:1.45; }
        .medical-footer strong { color:#b5c4d3; font-weight:650; }
        @media (max-width:760px) { .scan-title { font-size:1.5rem; } }
        </style>
        """,
        unsafe_allow_html=True,
    )


def _page_header(kicker: str, title: str, subtitle: str) -> None:
    st.markdown(
        f'<div class="workspace-head"><div class="scan-kicker">{escape(kicker)}</div>'
        f'<div class="scan-title">{escape(title)}</div><div class="scan-subtitle">{escape(subtitle)}</div></div>',
        unsafe_allow_html=True,
    )


def _load_model_selection() -> dict[str, Any]:
    selection = _read_json("configs/model_selection.json")
    return selection.get("models", {}) if isinstance(selection, dict) else {}


def _load_ensemble_settings() -> dict[str, Any]:
    settings = _read_json("configs/ensemble.json")
    return settings if isinstance(settings, dict) else {}


def _render_scan_workbench(config: dict[str, Any]) -> None:
    _page_header("Parkinson's disease · MRI research", "Parkinson analysis workbench",
                 "Review uploaded slices, model outputs, and research explanations.")
    notice = st.session_state.pop("mri_workflow_notice", None)
    if notice:
        st.success(notice)

    workflow = st.session_state.get("mri_workflow", {})
    sections = ["Scan", "Quality", "Prediction", "Explainability", "Report"]
    st.session_state.setdefault("workflow_section", "Scan")
    active = st.session_state["workflow_section"]
    nav_cols = st.columns(5)
    for index, section in enumerate(sections):
        with nav_cols[index]:
            if st.button(section, type="primary" if section == active else "secondary",
                         key=f"workflow_nav_{section.lower()}", use_container_width=True):
                st.session_state["workflow_section"] = section
                st.rerun()

    selection = _load_model_selection()
    max_bytes = int(config.get("security", {}).get("upload_size_limit_mb", 10)) * 1024 * 1024

    if active == "Scan":
        left, right = st.columns([2.1, 1.3], gap="large")
        with left:
            with st.container(border=True):
                st.markdown("#### Upload MRI image")
                uploaded_files = st.file_uploader(
                    "Upload one to five 2D slices from the same participant",
                    type=["jpg", "jpeg", "png", "bmp", "tif", "tiff"],
                    accept_multiple_files=True,
                    key="workbench_uploads",
                    help="NIfTI and complete 3D volumes are not supported by this model pipeline.",
                ) or []
                current_uploads = [(item.name, item.getvalue()) for item in uploaded_files]
                if current_uploads:
                    digest = hashlib.sha256()
                    for name, data in current_uploads:
                        digest.update(name.encode("utf-8")); digest.update(data)
                    fingerprint = digest.hexdigest()
                    if workflow.get("fingerprint") != fingerprint:
                        workflow = {"fingerprint": fingerprint, "uploads": current_uploads,
                                    "validated": False, "quality": [], "predictions": {},
                                    "explanations": {}, "explanations_done": False,
                                    "model_previews": {}, "pdf": None}
                        st.session_state["mri_workflow"] = workflow
                uploads = current_uploads or workflow.get("uploads", [])
                if uploads:
                    names = [name for name, _ in uploads]
                    chosen = st.selectbox("Displayed slice", names, key="workbench_slice_view")
                    from src.preprocessing.image import load_pil_image
                    try:
                        image = load_pil_image(dict(uploads)[chosen])
                        st.image(image, caption=f"{chosen}  ·  {image.width} × {image.height}", width="stretch")
                        if len(uploads) > 1:
                            st.image([load_pil_image(data) for _, data in uploads], caption=names, width=125)
                    except ValueError as exc:
                        st.error(f"Could not open uploaded image: {exc}")
                    if len(uploads) < 5:
                        st.caption(f"{len(uploads)} of 5 expected slices. Predictions can run, but the input will be marked incomplete.")
                else:
                    st.markdown("### No scan loaded")
                    st.caption("Choose one to five image files to start a research analysis.")
                    st.markdown("Supported formats: JPG, PNG, BMP, TIF")

        with right:
            with st.container(border=True):
                st.markdown("#### Study details")
                st.caption("Use a study code, not a direct personal identifier.")
                detail_left, detail_right = st.columns(2, gap="small")
                with detail_left:
                    study_id_value = st.text_input("Study ID", key="workbench_study_id", placeholder="e.g. PD-014")
                    sequence_value = st.selectbox("MRI sequence", ["Not specified", "T1-weighted", "T2-weighted", "FLAIR", "Other"], key="workbench_sequence")
                with detail_right:
                    scan_date_value = st.date_input("Scan date", value=None, key="workbench_scan_date")
                    orientation_value = st.selectbox("Slice orientation", ["Axial", "Coronal", "Sagittal", "Unknown"], key="workbench_orientation")
                if uploads:
                    st.metric("Slices", f"{len(uploads)} / 5")
                    total_bytes = sum(len(data) for _, data in uploads)
                    size_text = f"{total_bytes / 1024:.1f} KB" if total_bytes < 1024 * 1024 else f"{total_bytes / (1024 * 1024):.1f} MB"
                    st.metric("Total file size", size_text)
                st.caption("Input type: 2D MRI slice images")

        current_study_details = {
            "study_id": str(study_id_value).strip(),
            "scan_date": scan_date_value,
            "sequence": sequence_value,
            "orientation": orientation_value,
        }
        if workflow.get("study_details") != current_study_details:
            workflow["study_details"] = current_study_details
            workflow["pdf"] = None
            workflow.pop("pdf_version", None)
            workflow.pop("pdf_details", None)
            st.session_state["mri_workflow"] = workflow

        st.markdown("")
        button_cols = st.columns([10, 3, 10])
        with button_cols[1]:
            validate_clicked = st.button("Validate scan", type="primary", disabled=not bool(uploads),
                                         key="validate_scan", use_container_width=True)
        if validate_clicked:
            if len(uploads) > 5:
                st.error("Upload no more than five slices from one participant.")
            elif any(len(data) > max_bytes for _, data in uploads):
                st.error(f"Each image must be no larger than {max_bytes // (1024 * 1024)} MB.")
            else:
                from src.preprocessing.image import assess_image_quality, load_pil_image, preprocessing_preview_image
                quality, originals = [], []
                try:
                    for name, data in uploads:
                        image = load_pil_image(data)
                        assessment = assess_image_quality(image, config)
                        assessment["width"], assessment["height"] = image.size
                        preview = io.BytesIO()
                        preprocessing_preview_image(image, config).save(preview, format="PNG")
                        assessment["preprocessed_preview"] = preview.getvalue()
                        quality.append(assessment); originals.append(image)
                    workflow.update({"uploads": uploads, "quality": quality, "originals": originals,
                                     "validated": True, "predictions": {}, "explanations": {},
                                     "explanations_done": False, "model_previews": {}, "pdf": None})
                    st.session_state["mri_workflow"] = workflow
                    st.session_state["workflow_section"] = "Quality"
                    st.session_state["mri_workflow_notice"] = "Scan validated. Quality results are ready."
                    st.rerun()
                except (ValueError, OSError) as exc:
                    st.error(f"Upload validation failed: {exc}")

    elif active == "Quality":
        if not workflow.get("validated"):
            st.info("Load a scan and validate it before reviewing image quality.")
            if st.button("Return to scan upload", key="quality_back_to_scan"):
                st.session_state["workflow_section"] = "Scan"; st.rerun()
        else:
            with st.container(border=True):
                st.markdown("#### Quality assessment")
                rows = []
                for (name, _), item in zip(workflow["uploads"], workflow["quality"]):
                    rows.append({"Slice": name, "Dimensions": f"{item['width']} × {item['height']}",
                                 "Screen": item["status"], "Score": item["score"],
                                 "Contrast": item["contrast"], "Blur": item["blur_score"],
                                 "Flags": "; ".join(item["warnings"]) or "No heuristic flags"})
                _dataframe(rows)
                chosen = st.selectbox("Preview slice", [name for name, _ in workflow["uploads"]], key="quality_slice")
                index = [name for name, _ in workflow["uploads"]].index(chosen)
                before, after = st.columns(2)
                with before:
                    st.caption("Uploaded image"); st.image(workflow["originals"][index], width=400)
                with after:
                    st.caption("Standardized preview"); st.image(workflow["quality"][index]["preprocessed_preview"], width=400)
                st.caption("These quality scores are automated heuristics and cannot determine clinical suitability.")
            if st.button("Run four-model prediction", type="primary", key="run_predictions_from_quality"):
                results, errors, model_previews = {}, {}, {}
                from src.inference.ensemble import combine_model_predictions
                from src.preprocessing.image import load_pil_image, preprocessing_preview_image
                progress = st.progress(0.0, text="Preparing model inference")
                sources = [data for _, data in workflow["uploads"]]
                for index, model_name in enumerate(MODEL_ORDER):
                    try:
                        record = selection[model_name]
                        bundle = _get_model_bundle(record["checkpoint"])
                        model_previews[model_name] = preprocessing_preview_image(load_pil_image(sources[len(sources) // 2]), bundle.config)
                        results[model_name] = predict_subject_images(bundle, sources, include_explanations=False)
                    except (MissingDependencyError, FileNotFoundError, ValueError, RuntimeError, KeyError) as exc:
                        errors[model_name] = str(exc)
                    progress.progress((index + 1) / len(MODEL_ORDER), text=f"Model {index + 1} of {len(MODEL_ORDER)}")
                ensemble = None
                ensemble_settings = _load_ensemble_settings()
                if ensemble_settings:
                    try:
                        ensemble = combine_model_predictions(
                            results,
                            ensemble_settings["weights"],
                            threshold=float(ensemble_settings.get("threshold", 0.5)),
                            abstain_margin=float(ensemble_settings.get("abstain_margin", 0.03)),
                            minimum_models=int(ensemble_settings.get("minimum_models", 3)),
                        )
                    except (KeyError, TypeError, ValueError) as exc:
                        errors["ensemble"] = str(exc)
                workflow.update({"predictions": results, "prediction_errors": errors,
                                 "model_previews": model_previews, "explanations": {},
                                 "ensemble": ensemble, "explanations_done": False, "pdf": None})
                st.session_state["mri_workflow"] = workflow
                st.session_state["workflow_section"] = "Prediction"
                st.session_state["mri_workflow_notice"] = f"Prediction complete for {len(results)} of {len(MODEL_ORDER)} models."
                st.rerun()

    elif active == "Prediction":
        if not workflow.get("predictions"):
            st.info("Complete image quality review to run the four-model prediction stage.")
            if st.button("Go to quality review", key="prediction_back_to_quality"):
                st.session_state["workflow_section"] = "Quality"; st.rerun()
        else:
            if workflow.get("ensemble") is None:
                ensemble_settings = _load_ensemble_settings()
                if ensemble_settings:
                    from src.inference.ensemble import combine_model_predictions
                    try:
                        workflow["ensemble"] = combine_model_predictions(
                            workflow["predictions"], ensemble_settings["weights"],
                            threshold=float(ensemble_settings.get("threshold", 0.5)),
                            abstain_margin=float(ensemble_settings.get("abstain_margin", 0.01)),
                            minimum_models=int(ensemble_settings.get("minimum_models", 3)),
                        )
                        st.session_state["mri_workflow"] = workflow
                    except (KeyError, TypeError, ValueError) as exc:
                        workflow.setdefault("prediction_errors", {})["ensemble"] = str(exc)
            st.markdown("#### Prediction summary")
            cards = st.columns(4)
            for index, model_name in enumerate(MODEL_ORDER):
                result = workflow["predictions"].get(model_name)
                with cards[index]:
                    with st.container(border=True):
                        st.markdown(f"**{MODEL_LABELS[model_name]}**")
                        if result:
                            st.metric("Class", result["prediction"], f"{result['confidence']:.1%} confidence")
                            st.progress(float(result["parkinson_probability"]), text=f"Parkinson {result['parkinson_probability']:.1%}")
                            st.caption(f"Normal {result['normal_probability']:.1%} · {result['slice_count']}/5 slices")
                            if result.get("uncertain"):
                                st.warning("Low score separation")
                        else:
                            st.error(workflow.get("prediction_errors", {}).get(model_name, "Unavailable"))
            results = workflow["predictions"]
            labels = [result["prediction"] for result in results.values()]
            ensemble = workflow.get("ensemble")
            if ensemble:
                with st.container(border=True):
                    st.markdown("#### Validation-weighted ensemble")
                    result_cols = st.columns(4)
                    decision_label = "INCONCLUSIVE" if ensemble["decision"] == "Inconclusive" else ensemble["decision"]
                    result_cols[0].metric("Ensemble result", decision_label)
                    result_cols[1].metric("Normal score", f"{ensemble['normal_probability']:.1%}")
                    result_cols[2].metric("Parkinson score", f"{ensemble['parkinson_probability']:.1%}")
                    result_cols[3].metric("Model agreement", f"{ensemble['model_agreement']:.0%}")
                    st.progress(float(ensemble["parkinson_probability"]), text="Weighted Parkinson score")
                    st.caption(ensemble["reason"])
                    st.caption(ensemble["probability_notice"])
                    with st.expander("How the ensemble score is formed"):
                        weight_rows = [{"Model": MODEL_LABELS.get(name, name), "Applied weight": _percent(weight)}
                                       for name, weight in ensemble["weights"].items()]
                        _dataframe(weight_rows)
                        ensemble_settings = _load_ensemble_settings()
                        st.caption(ensemble_settings.get("weight_method", "Weights are normalized over models with usable predictions."))
                        st.caption(f"Decision threshold: {ensemble['threshold']:.2f}; inconclusive band: ±{ensemble['abstain_margin']:.2f}.")
            elif labels:
                st.warning(workflow.get("prediction_errors", {}).get("ensemble", "The validation-weighted ensemble configuration is unavailable."))
            if workflow.get("model_previews"):
                with st.container(border=True):
                    st.markdown("#### Preprocessing used by each model")
                    names = list(workflow["model_previews"])
                    st.image([workflow["model_previews"][name] for name in names],
                             caption=[MODEL_LABELS[name] for name in names], width=190)
            st.caption(CONFIDENCE_NOTICE)
            if st.button("Generate explainability maps", type="primary", key="run_explainability_from_prediction"):
                explainable, errors = {}, {}
                sources = [data for _, data in workflow["uploads"]]
                progress = st.progress(0.0, text="Generating explanation maps")
                for index, model_name in enumerate(MODEL_ORDER):
                    if model_name not in workflow["predictions"]:
                        progress.progress((index + 1) / len(MODEL_ORDER), text=f"Skipped {MODEL_LABELS[model_name]}")
                        continue
                    try:
                        bundle = _get_model_bundle(selection[model_name]["checkpoint"])
                        explainable[model_name] = predict_subject_images(bundle, sources, include_explanations=True)
                    except (MissingDependencyError, FileNotFoundError, ValueError, RuntimeError, KeyError) as exc:
                        errors[model_name] = str(exc)
                    progress.progress((index + 1) / len(MODEL_ORDER), text=f"Model {index + 1} of {len(MODEL_ORDER)}")
                workflow["explanations"] = explainable
                workflow["explanation_errors"] = errors
                workflow["explanations_done"] = True
                workflow["pdf"] = None
                st.session_state["mri_workflow"] = workflow
                st.session_state["workflow_section"] = "Explainability"
                st.session_state["mri_workflow_notice"] = "Explainability pass complete. Review highlighted regions cautiously."
                st.rerun()

    elif active == "Explainability":
        if not workflow.get("explanations_done"):
            st.info("Run predictions first. The explanation pass uses the selected slice and model outputs.")
            if st.button("Return to prediction results", key="xai_back_to_prediction"):
                st.session_state["workflow_section"] = "Prediction"; st.rerun()
        else:
            st.caption(GRADCAM_NOTICE)
            maps = workflow.get("explanations", {})
            for model_name in MODEL_ORDER:
                result = maps.get(model_name)
                if not result:
                    continue
                gradcam = result.get("gradcam") or {}
                attention = result.get("attention") or {}
                if gradcam.get("overlay_image") is not None or attention.get("overlay_image") is not None:
                    with st.container(border=True):
                        st.markdown(f"#### {MODEL_LABELS[model_name]}")
                        cols = st.columns(3)
                        if workflow.get("uploads"):
                            with cols[0]: st.image(workflow["uploads"][len(workflow["uploads"]) // 2][1], caption="Input slice", width="stretch")
                        if gradcam.get("overlay_image") is not None:
                            with cols[1]: st.image(gradcam["heatmap_image"], caption="Grad-CAM heatmap", width="stretch")
                            with cols[2]: st.image(gradcam["overlay_image"], caption="Grad-CAM overlay", width="stretch")
                            st.caption(gradcam.get("notice", GRADCAM_NOTICE))
                        if attention.get("overlay_image") is not None:
                            st.markdown("**CNN–Transformer attention**")
                            attention_cols = st.columns(2)
                            with attention_cols[0]: st.image(attention["heatmap_image"], caption="Last-layer CLS attention", width="stretch")
                            with attention_cols[1]: st.image(attention["overlay_image"], caption="Attention overlay", width="stretch")
                            st.caption(attention.get("notice", "Transformer attention is not a validated disease biomarker."))
                        st.caption("Grad-CAM is a coarse attribution map, not a lesion outline. Transformer attention is last-layer CLS-to-patch attention and is not class-specific. Neither map is a validated disease biomarker.")
                elif gradcam.get("notice") or attention.get("notice"):
                    st.caption(f"{MODEL_LABELS[model_name]} explanation: {gradcam.get('notice') or attention.get('notice')}")
            if workflow.get("explanation_errors"):
                _dataframe([{"Model": MODEL_LABELS[name], "Status": message}
                            for name, message in workflow["explanation_errors"].items()])
            if st.button("Build prediction report", type="primary", key="build_report_from_explainability"):
                from src.reports.prediction_pdf import prediction_report_pdf
                summary = _read_json("artifacts/model_evaluation/historical_tao_wu_test_summary.json") or {}
                metrics = {name: record.get("test", {}) for name, record in summary.get("models", {}).items()}
                best = max(metrics, key=lambda name: metrics[name].get("accuracy", -1)) if metrics else None
                try:
                    workflow["pdf"] = prediction_report_pdf(
                        workflow["uploads"], workflow["quality"], workflow["explanations"] or workflow["predictions"],
                        metrics, MODEL_LABELS.get(best, best),
                        study_details=workflow.get("study_details", {}),
                        ensemble_result=workflow.get("ensemble"),
                        prediction_errors=workflow.get("prediction_errors", {}))
                    workflow["pdf_version"] = 3
                    workflow["pdf_details"] = dict(workflow.get("study_details", {}))
                    st.session_state["mri_workflow"] = workflow
                    st.session_state["workflow_section"] = "Report"
                    st.session_state["mri_workflow_notice"] = "Prediction report is ready to download."
                    st.rerun()
                except (OSError, ValueError, RuntimeError) as exc:
                    st.error(f"Could not create the PDF: {exc}")

    else:
        if not workflow.get("predictions"):
            st.info("Run the prediction stage before building a report.")
            if st.button("Return to scan", key="report_back_to_scan"):
                st.session_state["workflow_section"] = "Scan"; st.rerun()
        else:
            if workflow.get("pdf") and (
                workflow.get("pdf_version") != 3
                or workflow.get("pdf_details") != workflow.get("study_details", {})
            ):
                workflow["pdf"] = None
                workflow.pop("pdf_version", None)
                workflow.pop("pdf_details", None)
                st.session_state["mri_workflow"] = workflow
            with st.container(border=True):
                st.markdown("#### Research report")
                st.write("The PDF includes scan details, quality checks, all available model predictions and confidence scores, ensemble disagreement and weights, probability graphs, and available explanation maps.")
                if not workflow.get("pdf"):
                    st.info("Complete the explainability stage to build the report.")
                    if st.button("Return to explainability", key="report_back_to_xai"):
                        st.session_state["workflow_section"] = "Explainability"; st.rerun()
                else:
                    study_id = st.session_state.get("workbench_study_id", "").strip()
                    safe_id = "".join(character for character in study_id if character.isalnum() or character in "-_ ").strip().replace(" ", "_") or "research_case"
                    st.download_button("Download PDF report", data=workflow["pdf"], file_name=f"{safe_id}_mri_research_report.pdf", mime="application/pdf", type="primary")


def _comparison_rows(source: dict[str, Any] | list[Any] | None, metric_key: str) -> list[dict[str, Any]]:
    if not isinstance(source, dict):
        return []
    models = source.get("models", {})
    rows = []
    if isinstance(models, list):
        for record in models:
            metrics = record.get(metric_key, record.get("metrics", {}))
            rows.append({"Model": MODEL_LABELS.get(record.get("model", record.get("name", "")), record.get("model", record.get("name", ""))), **metrics})
    elif isinstance(models, dict):
        for name, record in models.items():
            metrics = record.get(metric_key, record.get("test", {}))
            rows.append({"Model": MODEL_LABELS.get(name, name), **metrics})
    return rows


def _render_model_comparison() -> None:
    _page_header("Performance dashboard", "Model comparison",
                 "Validation results for the active tuned checkpoints, with earlier test results shown separately.")
    tabs = st.tabs(["Kaggle image-grouped evaluation", "Participant-held-out evaluation", "OpenNeuro ds005892 CV"])
    with tabs[0]:
        st.info("The image-grouped Kaggle experiment is not part of this final participant-level tuning run.")
    with tabs[1]:
        tuning = _read_json("artifacts/model_evaluation/active_validation_selection.json")
        historical = _read_json("artifacts/model_evaluation/historical_tao_wu_test_summary.json")
        st.warning("Active checkpoints were selected using eight validation participants. The test set was not rerun after tuning. Historical test metrics below belong to the earlier checkpoints and do not describe the active models.")
        selected = tuning.get("selected_by_model", {}) if isinstance(tuning, dict) else {}
        rows = []
        for name, record in selected.items():
            metrics = record.get("validation_metrics", {})
            rows.append({"Model": MODEL_LABELS.get(name, name), "Selected setting": record.get("trial", ""),
                         "Validation accuracy": _percent(metrics.get("accuracy")),
                         "Sensitivity": _percent(metrics.get("sensitivity")),
                         "Specificity": _percent(metrics.get("specificity")),
                         "F1": _percent(metrics.get("f1")),
                         "ROC-AUC": f"{metrics['roc_auc']:.3f}" if metrics.get("roc_auc") is not None else "N/A"})
        if rows:
            _dataframe(rows)
            import pandas as pd
            chart = pd.DataFrame([{"Model": row["Model"], "Validation accuracy": float(selected[name]["validation_metrics"].get("accuracy", 0))}
                                  for name, row in zip(selected, rows)])
            st.bar_chart(chart.set_index("Model"), y_label="Validation accuracy")
            buffer = io.StringIO(); writer = csv.DictWriter(buffer, fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)
            st.download_button("Download tuned validation comparison", buffer.getvalue(), "tuned_validation_comparison.csv", "text/csv")
        else:
            st.info("Validation tuning results are not available yet.")
        old_models = historical.get("models", {}) if isinstance(historical, dict) else {}
        if old_models:
            st.markdown("#### Earlier frozen checkpoints · historical test results")
            _dataframe([{ "Model": MODEL_LABELS.get(name, name), "Test accuracy": _percent(record.get("test", {}).get("accuracy")),
                         "Sensitivity": _percent(record.get("test", {}).get("sensitivity")),
                         "Specificity": _percent(record.get("test", {}).get("specificity")),
                         "F1": _percent(record.get("test", {}).get("f1")),
                         "ROC-AUC": f"{record['test']['roc_auc']:.3f}" if record.get("test", {}).get("roc_auc") is not None else "N/A"}
                        for name, record in old_models.items()])

    with tabs[2]:
        cv = _read_json("artifacts/model_evaluation/openneuro_ds005892_cv/cross_validation_results.json")
        if not isinstance(cv, dict) or not cv.get("models"):
            st.info("OpenNeuro participant-level cross-validation results are not available yet.")
        else:
            st.warning("Exploratory five-fold participant-level cross-validation on 55 single-site participants. These results do not meet the 90–97% target and are not clinical validation.")
            st.caption("T1-weighted scans; Control versus PD-NC/PD-MCI. Each participant has one out-of-fold prediction; checkpoint selection used an inner validation split.")
            cv_rows = []
            for name, record in cv["models"].items():
                metrics = record.get("metrics", {})
                ci = metrics.get("accuracy_bootstrap_95_ci", [None, None])
                accuracy_text = _percent(metrics.get("accuracy"))
                if ci and ci[0] is not None:
                    accuracy_text += f" ({_percent(ci[0])}–{_percent(ci[1])})"
                cv_rows.append({"Model": MODEL_LABELS.get(name, name), "Accuracy (95% CI)": accuracy_text,
                                "Precision": _percent(metrics.get("precision")), "Sensitivity": _percent(metrics.get("sensitivity")),
                                "Specificity": _percent(metrics.get("specificity")), "F1": _percent(metrics.get("f1")),
                                "ROC-AUC": f"{metrics['roc_auc']:.3f}" if metrics.get("roc_auc") is not None else "N/A"})
            _dataframe(cv_rows)
            import pandas as pd
            chart = pd.DataFrame([{"Model": MODEL_LABELS.get(name, name), "Out-of-fold accuracy": record["metrics"].get("accuracy", 0)}
                                  for name, record in cv["models"].items()])
            st.bar_chart(chart.set_index("Model"), y_label="Out-of-fold accuracy")
            buffer = io.StringIO(); writer = csv.DictWriter(buffer, fieldnames=list(cv_rows[0])); writer.writeheader(); writer.writerows(cv_rows)
            st.download_button("Download OpenNeuro CV comparison", buffer.getvalue(), "openneuro_ds005892_cv_comparison.csv", "text/csv")


def _build_research_report() -> str:
    tuning = _read_json("artifacts/model_evaluation/active_validation_selection.json")
    historical = _read_json("artifacts/model_evaluation/historical_tao_wu_test_summary.json")
    lines = ["# Parkinson MRI model evaluation", "", DISCLAIMER, "",
             "## Active tuned checkpoints · validation only", "",
             "Checkpoint selection used validation balanced accuracy, then validation ROC-AUC, then lower cross-entropy. The validation cohort has eight participants (four per class). The held-out test set was not reopened during the additional tuning rounds.", "",
             "| Model | Setting | Validation accuracy | Sensitivity | Specificity | F1 | ROC-AUC |", "|---|---|---:|---:|---:|---:|---:|"]
    for name, record in (tuning.get("selected_by_model", {}) if isinstance(tuning, dict) else {}).items():
        m = record.get("validation_metrics", {})
        lines.append(f"| {MODEL_LABELS.get(name, name)} | {record.get('trial', '')} | {_percent(m.get('accuracy'))} | {_percent(m.get('sensitivity'))} | {_percent(m.get('specificity'))} | {_percent(m.get('f1'))} | {m.get('roc_auc', 'N/A')} |")
    external = _read_json("artifacts/model_evaluation/openneuro_ds005892_cv/cross_validation_results.json")
    lines.extend(["", "## OpenNeuro ds005892 · five-fold participant-level cross-validation", "",
                  "This independent, single-site T1 cohort includes 55 participants. Each participant has one out-of-fold prediction; checkpoint selection used only an inner validation split. These exploratory results did not reach the requested 90–97% range.", "",
                  "| Model | Accuracy | Precision | Sensitivity | Specificity | F1 | ROC-AUC |", "|---|---:|---:|---:|---:|---:|---:|"])
    for name, record in (external.get("models", {}) if isinstance(external, dict) else {}).items():
        m = record.get("metrics", {})
        lines.append(f"| {MODEL_LABELS.get(name, name)} | {_percent(m.get('accuracy'))} | {_percent(m.get('precision'))} | {_percent(m.get('sensitivity'))} | {_percent(m.get('specificity'))} | {_percent(m.get('f1'))} | {m.get('roc_auc', 'N/A')} |")
    lines.extend(["", "## Earlier frozen checkpoints · historical test results", "",
                  "These results are from checkpoints trained before the additional tuning rounds. They do not describe the active tuned checkpoints.", "",
                  "| Model | Test accuracy | Sensitivity | Specificity | F1 | ROC-AUC |", "|---|---:|---:|---:|---:|---:|"])
    for name, record in (historical.get("models", {}) if isinstance(historical, dict) else {}).items():
        m = record.get("test", {})
        lines.append(f"| {MODEL_LABELS.get(name, name)} | {_percent(m.get('accuracy'))} | {_percent(m.get('sensitivity'))} | {_percent(m.get('specificity'))} | {_percent(m.get('f1'))} | {m.get('roc_auc', 'N/A')} |")
    lines.extend(["", "In the original Tao Wu split, one participant changes accuracy by 12.5 percentage points. In the 55-person OpenNeuro out-of-fold analysis, one participant changes it by about 1.8 points. Both studies are small and single-site; independent multisite validation is still needed. These results are exploratory and are not clinical validation."])
    return "\n".join(lines) + "\n"


def _render_research_report() -> None:
    _page_header("Document center", "Research report", "Build a downloadable summary from saved evaluation artifacts.")
    st.info("Report generation uses saved metrics. It does not retrain models or tune against test data.")
    if st.button("Generate evaluation report", type="primary", key="generate_evaluation_report"):
        st.session_state["evaluation_report_markdown"] = _build_research_report()
    report = st.session_state.get("evaluation_report_markdown")
    if report:
        st.download_button("Download Markdown report", report, "parkinsons_mri_evaluation_report.md", "text/markdown")
        with st.expander("Preview report", expanded=True):
            st.markdown(report)
    else:
        st.caption("Select Generate evaluation report to create the current summary.")


def run_app() -> None:
    config = load_config()
    st.set_page_config(page_title="MRI Research Workbench", layout="wide", initial_sidebar_state="collapsed")
    _style()
    _render_scan_workbench(config)

    st.markdown(
        f'<div class="medical-footer"><strong>Research use only.</strong> {escape(DISCLAIMER)}</div>',
        unsafe_allow_html=True,
    )


if st is None:
    raise RuntimeError("Streamlit is required to run the web app. Install dependencies with 'pip install -r requirements.txt'.")

run_app()
