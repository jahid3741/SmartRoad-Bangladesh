"""SmartRoad Bangladesh — Local Streamlit + Folium Web Prototype.

Runs smoothly on CPU once trained weights (ann_model.pth, cnn_model.pth) from
Google Colab are placed in models/.

Launch:
    streamlit run app.py
"""

from __future__ import annotations

import html
import math
import os
from datetime import datetime
from typing import Dict, List, Optional, Tuple

import folium
import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st
from PIL import ExifTags, Image
from streamlit_folium import st_folium

from models import (
    CLASS_NAMES,
    MARKER_COLOR_NAME_MAP,
    MARKER_HEX_COLOR_MAP,
    get_model_size_mb,
    get_priority,
    load_checkpoint,
    predict_image,
)

# Paths & constants
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
ANN_MODEL_PATH = os.path.join(BASE_DIR, "models", "ann_model.pth")
CNN_MODEL_PATH = os.path.join(BASE_DIR, "models", "cnn_model.pth")
DB_DIR = os.path.join(BASE_DIR, "database")
REPORTS_CSV = os.path.join(DB_DIR, "reports.csv")

CLUSTER_RADIUS_METERS = 20.0
BANGLADESH_CENTER = [23.6850, 90.3563]

REPORT_COLUMNS = [
    "report_id",
    "class",
    "priority",
    "confidence",
    "model_used",
    "latitude",
    "longitude",
    "location_name",
    "notes",
    "report_count",
    "created_at",
    "last_reported_at",
]

PRIORITY_BADGE_COLORS = {
    "High": ("#D32F2F", "#FFEBEE"),
    "Medium": ("#EF6C00", "#FFF3E0"),
    "Low": ("#2E7D32", "#E8F5E9"),
}

PROBLEM_DESCRIPTION_MAP: Dict[str, str] = {
    "Major Damage": "Severe road damage (large potholes, deep cracks, or broken asphalt) — urgent repair needed.",
    "Manhole": "Open, sunken, or protruding manhole cover — immediate safety hazard for vehicles & pedestrians.",
    "Minor Damage": "Minor surface cracks, small potholes, or rough asphalt patch — schedule routine maintenance.",
    "Speed Breaker": "Speed breaker / road hump detected — verify paint markings and warning signs.",
    "Normal Road": "Normal / good road surface with no visible damage — no repair required.",
}


def _dms_to_decimal(dms, ref: str) -> Optional[float]:
    """Convert EXIF GPS (deg, min, sec) tuple to signed decimal degrees."""
    try:
        vals = [float(x.numerator) / float(x.denominator) if hasattr(x, "numerator") else float(x) for x in dms]
        if len(vals) != 3:
            return None
        deg, mins, secs = vals
        dec = deg + mins / 60.0 + secs / 3600.0
        if ref in ("S", "W"):
            dec = -dec
        return round(dec, 6)
    except Exception:
        return None


def extract_exif_gps(pil_image: Image.Image) -> Optional[Tuple[float, float]]:
    """Extract (latitude, longitude) from photo EXIF GPSInfo if present."""
    try:
        exif = pil_image.getexif()
        if not exif:
            return None
        gps_ifd = None
        for tag_id, value in exif.items():
            tag_name = ExifTags.TAGS.get(tag_id, tag_id)
            if tag_name == "GPSInfo":
                gps_ifd = exif.get_ifd(tag_id) if hasattr(exif, "get_ifd") else value
                break
        if not gps_ifd:
            return None
        gps_data = {ExifTags.GPSTAGS.get(k, k): v for k, v in gps_ifd.items()}
        lat_dms = gps_data.get("GPSLatitude")
        lat_ref = gps_data.get("GPSLatitudeRef", "N")
        lon_dms = gps_data.get("GPSLongitude")
        lon_ref = gps_data.get("GPSLongitudeRef", "E")
        if not lat_dms or not lon_dms:
            return None
        lat = _dms_to_decimal(lat_dms, str(lat_ref))
        lon = _dms_to_decimal(lon_dms, str(lon_ref))
        if lat is not None and lon is not None and -90.0 <= lat <= 90.0 and -180.0 <= lon <= 180.0:
            return lat, lon
    except Exception:
        return None
    return None


def build_location_picker_map(lat: float, lon: float, label: str = "Selected Road Location") -> folium.Map:
    """Create a focused Folium map showing the current GPS pin (click anywhere to move it)."""
    m = folium.Map(location=[lat, lon], zoom_start=14, tiles="OpenStreetMap", control_scale=True)
    folium.Marker(
        location=[lat, lon],
        tooltip=f"{label}: {lat:.6f}, {lon:.6f}",
        popup=f"<b>{html.escape(label)}</b><br/>Lat: {lat:.6f}<br/>Lon: {lon:.6f}",
        icon=folium.Icon(color="red", icon="info-sign"),
    ).add_to(m)
    return m


# ---------------------------------------------------------------------------
# Geospatial clustering & CSV database helpers
# ---------------------------------------------------------------------------
def haversine_distance_meters(
    lat1: float, lon1: float, lat2: float, lon2: float
) -> float:
    """Compute great-circle distance in meters between two GPS coordinates."""
    earth_radius_m = 6_371_000.0
    phi1 = math.radians(lat1)
    phi2 = math.radians(lat2)
    d_phi = math.radians(lat2 - lat1)
    d_lambda = math.radians(lon2 - lon1)

    a = (
        math.sin(d_phi / 2.0) ** 2
        + math.cos(phi1) * math.cos(phi2) * math.sin(d_lambda / 2.0) ** 2
    )
    c = 2.0 * math.atan2(math.sqrt(a), math.sqrt(max(1.0 - a, 0.0)))
    return earth_radius_m * c


def ensure_database() -> None:
    os.makedirs(DB_DIR, exist_ok=True)
    if not os.path.isfile(REPORTS_CSV):
        pd.DataFrame(columns=REPORT_COLUMNS).to_csv(REPORTS_CSV, index=False)


def load_reports() -> pd.DataFrame:
    ensure_database()
    try:
        df = pd.read_csv(REPORTS_CSV)
    except Exception:
        df = pd.DataFrame(columns=REPORT_COLUMNS)
    for col in REPORT_COLUMNS:
        if col not in df.columns:
            df[col] = ""
    if not df.empty:
        df["latitude"] = pd.to_numeric(df["latitude"], errors="coerce")
        df["longitude"] = pd.to_numeric(df["longitude"], errors="coerce")
        df["confidence"] = pd.to_numeric(df["confidence"], errors="coerce").fillna(0.0)
        df["report_count"] = (
            pd.to_numeric(df["report_count"], errors="coerce").fillna(1).astype(int)
        )
        df["report_id"] = (
            pd.to_numeric(df["report_id"], errors="coerce").fillna(0).astype(int)
        )
        df["notes"] = df["notes"].fillna("").astype(str)
        df["location_name"] = df["location_name"].fillna("").astype(str)
    return df[REPORT_COLUMNS]


def save_or_cluster_report(
    predicted_class: str,
    confidence: float,
    model_used: str,
    latitude: float,
    longitude: float,
    location_name: str,
    notes: str,
) -> Tuple[bool, int, int, float]:
    """Save a new report or cluster into an existing same-class report within 20 m.

    Returns:
        (was_clustered, report_id, new_report_count, distance_m)
    """
    df = load_reports()
    now_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    priority = get_priority(predicted_class)
    clean_loc = location_name.strip()
    clean_notes = notes.strip()

    nearest_idx: Optional[int] = None
    nearest_dist = float("inf")

    if not df.empty:
        same_class = df[df["class"] == predicted_class]
        for idx, row in same_class.iterrows():
            if pd.isna(row["latitude"]) or pd.isna(row["longitude"]):
                continue
            dist = haversine_distance_meters(
                latitude, longitude, float(row["latitude"]), float(row["longitude"])
            )
            if dist <= CLUSTER_RADIUS_METERS and dist < nearest_dist:
                nearest_dist = dist
                nearest_idx = int(idx)

    if nearest_idx is not None:
        new_count = int(df.at[nearest_idx, "report_count"]) + 1
        df.at[nearest_idx, "report_count"] = new_count
        df.at[nearest_idx, "last_reported_at"] = now_str
        df.at[nearest_idx, "confidence"] = max(
            float(df.at[nearest_idx, "confidence"]), round(float(confidence), 2)
        )
        if clean_notes:
            existing_notes = str(df.at[nearest_idx, "notes"]).strip()
            if existing_notes:
                df.at[nearest_idx, "notes"] = f"{existing_notes} | {clean_notes}"
            else:
                df.at[nearest_idx, "notes"] = clean_notes
        if clean_loc and not str(df.at[nearest_idx, "location_name"]).strip():
            df.at[nearest_idx, "location_name"] = clean_loc

        report_id = int(df.at[nearest_idx, "report_id"])
        df.to_csv(REPORTS_CSV, index=False)
        return True, report_id, new_count, nearest_dist

    next_id = int(df["report_id"].max()) + 1 if not df.empty else 1
    new_row = {
        "report_id": next_id,
        "class": predicted_class,
        "priority": priority,
        "confidence": round(float(confidence), 2),
        "model_used": model_used,
        "latitude": round(float(latitude), 6),
        "longitude": round(float(longitude), 6),
        "location_name": clean_loc,
        "notes": clean_notes,
        "report_count": 1,
        "created_at": now_str,
        "last_reported_at": now_str,
    }
    updated_df = pd.concat([df, pd.DataFrame([new_row])], ignore_index=True)
    updated_df.to_csv(REPORTS_CSV, index=False)
    return False, next_id, 1, 0.0


# ---------------------------------------------------------------------------
# Cached model loader (CPU inference)
# ---------------------------------------------------------------------------
@st.cache_resource(show_spinner=False)
def get_loaded_model(model_key: str, checkpoint_path: str, file_mtime: float):
    """Load model checkpoint on CPU; cache invalidates when file timestamp changes."""
    _ = file_mtime  # Used as cache-busting key
    return load_checkpoint(model_key, checkpoint_path, device="cpu")


# ---------------------------------------------------------------------------
# UI rendering helpers
# ---------------------------------------------------------------------------
def render_priority_badge(priority: str) -> None:
    fg, bg = PRIORITY_BADGE_COLORS.get(priority, ("#37474F", "#ECEFF1"))
    st.markdown(
        f"""
        <div style="
            display:inline-block;
            padding:6px 14px;
            border-radius:999px;
            background:{bg};
            color:{fg};
            font-weight:700;
            font-size:0.95rem;
            border:1px solid {fg};
            margin:4px 0 10px 0;">
            Maintenance Priority: {html.escape(priority)}
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_probability_chart(probabilities: Dict[str, float], title: str) -> None:
    labels = list(probabilities.keys())
    values = [probabilities[k] for k in labels]
    colors = [MARKER_HEX_COLOR_MAP.get(k, "#1E88E5") for k in labels]

    fig, ax = plt.subplots(figsize=(5.5, 3.0))
    bars = ax.barh(labels, values, color=colors, edgecolor="#37474F", linewidth=0.5)
    ax.set_xlim(0, 108)
    ax.set_xlabel("Probability (%)")
    ax.set_title(title, fontsize=10.5, fontweight="bold")
    ax.invert_yaxis()
    ax.grid(axis="x", linestyle="--", alpha=0.35)
    for bar, val in zip(bars, values):
        ax.text(
            val + 1.5,
            bar.get_y() + bar.get_height() / 2.0,
            f"{val:.1f}%",
            va="center",
            fontsize=8.5,
        )
    fig.tight_layout()
    st.pyplot(fig, use_container_width=True)
    plt.close(fig)


def render_prediction_card(title: str, result: Dict[str, object]) -> None:
    pred_class = str(result["predicted_class"])
    confidence = float(result["confidence"])
    priority = str(result["priority"])
    infer_ms = float(result["inference_ms"])
    probs = result["probabilities"]

    st.subheader(title)
    c1, c2, c3 = st.columns(3)
    c1.metric("Predicted Class", pred_class)
    c2.metric("Confidence", f"{confidence:.2f}%")
    c3.metric("Inference (CPU)", f"{infer_ms:.1f} ms")
    render_priority_badge(priority)
    problem_desc = PROBLEM_DESCRIPTION_MAP.get(pred_class, "")
    if problem_desc:
        st.info(f"**Main Road Problem:** {problem_desc}")
    if isinstance(probs, dict):
        render_probability_chart(probs, f"{title} — Class Probabilities")


def build_reports_map(df: pd.DataFrame) -> folium.Map:
    """Create an OpenStreetMap Folium map centered on Bangladesh with exact pins."""
    road_map = folium.Map(
        location=BANGLADESH_CENTER,
        zoom_start=7,
        tiles="OpenStreetMap",
        control_scale=True,
    )

    valid_coords: List[List[float]] = []
    for _, row in df.iterrows():
        if pd.isna(row["latitude"]) or pd.isna(row["longitude"]):
            continue
        lat = float(row["latitude"])
        lon = float(row["longitude"])
        valid_coords.append([lat, lon])

        cls = str(row["class"])
        priority = str(row["priority"])
        conf = float(row["confidence"])
        count = int(row["report_count"])
        loc_name = html.escape(str(row["location_name"]) or "Unspecified location")
        notes = html.escape(str(row["notes"]) or "No notes")
        color_hex = MARKER_HEX_COLOR_MAP.get(cls, "#1976D2")

        # Scale radius gently with report_count so clustered hotspots stand out
        radius = min(8 + (count - 1) * 2.5, 22)

        popup_html = f"""
        <div style="font-family: sans-serif; font-size: 13px; min-width: 220px;">
            <div style="font-weight:700; font-size:14px; margin-bottom:4px;">
                Report #{int(row['report_id'])} — {html.escape(cls)}
            </div>
            <div><b>Main Problem:</b> {html.escape(PROBLEM_DESCRIPTION_MAP.get(cls, cls))}</div>
            <div><b>Priority:</b> {html.escape(priority)}</div>
            <div><b>Confidence:</b> {conf:.1f}% ({html.escape(str(row['model_used']))})</div>
            <div><b>Report Count:</b> {count}</div>
            <div><b>Location:</b> {loc_name}</div>
            <div><b>Coords:</b> {lat:.6f}, {lon:.6f}</div>
            <div><b>Notes:</b> {notes}</div>
            <div style="color:#666; font-size:11px; margin-top:4px;">
                First: {html.escape(str(row['created_at']))}<br/>
                Last: {html.escape(str(row['last_reported_at']))}
            </div>
        </div>
        """

        folium.CircleMarker(
            location=[lat, lon],
            radius=radius,
            color="#263238",
            weight=1.5,
            fill=True,
            fill_color=color_hex,
            fill_opacity=0.88,
            popup=folium.Popup(popup_html, max_width=320),
            tooltip=f"#{int(row['report_id'])} {cls} (Reports: {count})",
        ).add_to(road_map)

    if len(valid_coords) == 1:
        road_map.location = valid_coords[0]
        road_map.zoom_start = 15
    elif len(valid_coords) > 1:
        road_map.fit_bounds(valid_coords, padding=(30, 30))

    # Map color legend
    legend_html = """
    <div style="
        position: fixed;
        bottom: 24px;
        left: 24px;
        z-index: 9999;
        background-color: rgba(255, 255, 255, 0.94);
        border: 1px solid #90A4AE;
        border-radius: 8px;
        padding: 10px 12px;
        font-size: 12px;
        line-height: 1.5;
        box-shadow: 0 2px 6px rgba(0,0,0,0.15);">
        <div style="font-weight:700; margin-bottom:4px;">Road Condition Legend</div>
        <div><span style="display:inline-block;width:11px;height:11px;border-radius:50%;background:#E53935;border:1px solid #263238;margin-right:6px;"></span>Major Damage (High)</div>
        <div><span style="display:inline-block;width:11px;height:11px;border-radius:50%;background:#FB8C00;border:1px solid #263238;margin-right:6px;"></span>Manhole (High) / Speed Breaker (Med)</div>
        <div><span style="display:inline-block;width:11px;height:11px;border-radius:50%;background:#FDD835;border:1px solid #263238;margin-right:6px;"></span>Minor Damage (Medium)</div>
        <div><span style="display:inline-block;width:11px;height:11px;border-radius:50%;background:#43A047;border:1px solid #263238;margin-right:6px;"></span>Normal Road (Low)</div>
    </div>
    """
    road_map.get_root().html.add_child(folium.Element(legend_html))
    return road_map


# ---------------------------------------------------------------------------
# Main Streamlit app
# ---------------------------------------------------------------------------
def main() -> None:
    st.set_page_config(
        page_title="SmartRoad Bangladesh",
        page_icon="🛣️",
        layout="wide",
    )

    st.title("SmartRoad Bangladesh")
    st.caption(
        "Road Condition Classification (ANN vs. ResNet18+SE Attention CNN) & "
        "Community GPS Reporting with 20 m Haversine Clustering"
    )

    ann_available = os.path.isfile(ANN_MODEL_PATH)
    cnn_available = os.path.isfile(CNN_MODEL_PATH)

    # Sidebar controls
    with st.sidebar:
        st.header("Model Settings")
        model_choice = st.radio(
            "Select Model for Prediction",
            options=[
                "Attention CNN (ResNet18+SE)",
                "ANN Baseline",
                "Both (Side-by-Side)",
            ],
            index=2 if (ann_available and cnn_available) else (0 if cnn_available else 1),
        )

        st.markdown("**Checkpoint Status (`models/`)**")
        if ann_available:
            st.success(f"ANN ready ({get_model_size_mb(ANN_MODEL_PATH):.1f} MB)")
        else:
            st.warning("Missing `models/ann_model.pth`")

        if cnn_available:
            st.success(f"CNN ready ({get_model_size_mb(CNN_MODEL_PATH):.1f} MB)")
        else:
            st.warning("Missing `models/cnn_model.pth`")

        if not ann_available and not cnn_available:
            st.info(
                "Train both models in `SmartRoad_Training_Colab.ipynb` on Google Colab, "
                "then copy `ann_model.pth` and `cnn_model.pth` into `models/`."
            )

        st.divider()
        st.header("Map & Table Filters")
        selected_classes = st.multiselect(
            "Road Condition Class",
            options=CLASS_NAMES,
            default=CLASS_NAMES,
        )
        selected_priorities = st.multiselect(
            "Maintenance Priority",
            options=["High", "Medium", "Low"],
            default=["High", "Medium", "Low"],
        )
        min_report_count = st.number_input(
            "Minimum Report Count",
            min_value=1,
            max_value=100,
            value=1,
            step=1,
        )

    tab_classify, tab_map = st.tabs(["Classify & Report Road", "Community Reports Map"])

    # --- Tab 1: Upload, classify, and report ---
    with tab_classify:
        left_col, right_col = st.columns([1.0, 1.35])

        with left_col:
            st.subheader("1. Upload Road Image")
            uploaded_file = st.file_uploader(
                "Choose a Bangladeshi road photo",
                type=["jpg", "jpeg", "png", "webp"],
            )
            image: Optional[Image.Image] = None
            exif_gps: Optional[Tuple[float, float]] = None
            if uploaded_file is not None:
                raw_img = Image.open(uploaded_file)
                exif_gps = extract_exif_gps(raw_img)
                image = raw_img.convert("RGB")
                st.image(image, caption="Uploaded Road Image", use_container_width=True)

                file_sig = f"{uploaded_file.name}_{uploaded_file.size}"
                if st.session_state.get("last_uploaded_sig") != file_sig:
                    st.session_state["last_uploaded_sig"] = file_sig
                    if exif_gps is not None:
                        st.session_state["picked_lat"] = exif_gps[0]
                        st.session_state["picked_lon"] = exif_gps[1]
                        st.session_state["gps_source"] = "Photo EXIF GPS"
                    else:
                        st.session_state.setdefault("picked_lat", 23.810300)
                        st.session_state.setdefault("picked_lon", 90.412500)
                        st.session_state["gps_source"] = "Manual / Map Pin"

                if exif_gps is not None:
                    st.success(
                        f"GPS found in photo EXIF: **{exif_gps[0]:.6f}, {exif_gps[1]:.6f}** "
                        "(auto-filled below)."
                    )
                else:
                    st.caption(
                        "No GPS tag found in this image file. Click on the map below or enter "
                        "Latitude & Longitude manually."
                    )

        predictions: Dict[str, Dict[str, object]] = {}
        with right_col:
            st.subheader("2. Classification Results")
            if image is None:
                st.info("Upload a road image on the left to run inference.")
            else:
                run_ann = model_choice in ("ANN Baseline", "Both (Side-by-Side)")
                run_cnn = model_choice in (
                    "Attention CNN (ResNet18+SE)",
                    "Both (Side-by-Side)",
                )

                if run_ann:
                    if ann_available:
                        ann_model, ann_classes = get_loaded_model(
                            "ann", ANN_MODEL_PATH, os.path.getmtime(ANN_MODEL_PATH)
                        )
                        predictions["ANN Baseline"] = predict_image(
                            ann_model, image, "ann", device="cpu", class_names=ann_classes
                        )
                    else:
                        st.error("`models/ann_model.pth` not found.")

                if run_cnn:
                    if cnn_available:
                        cnn_model, cnn_classes = get_loaded_model(
                            "cnn", CNN_MODEL_PATH, os.path.getmtime(CNN_MODEL_PATH)
                        )
                        predictions["Attention CNN (ResNet18+SE)"] = predict_image(
                            cnn_model, image, "cnn", device="cpu", class_names=cnn_classes
                        )
                    else:
                        st.error("`models/cnn_model.pth` not found.")

                if len(predictions) == 2:
                    p_ann = predictions["ANN Baseline"]
                    p_cnn = predictions["Attention CNN (ResNet18+SE)"]
                    c_ann, c_cnn = st.columns(2)
                    with c_ann:
                        render_prediction_card("ANN Baseline", p_ann)
                    with c_cnn:
                        render_prediction_card("Attention CNN (ResNet18+SE)", p_cnn)

                    if p_ann["predicted_class"] == p_cnn["predicted_class"]:
                        st.success(
                            f"Both models agree: **{p_cnn['predicted_class']}** "
                            f"(Priority: **{p_cnn['priority']}**)."
                        )
                    else:
                        st.warning(
                            f"Models disagree — ANN predicted **{p_ann['predicted_class']}** "
                            f"({p_ann['confidence']:.1f}%), while CNN predicted "
                            f"**{p_cnn['predicted_class']}** ({p_cnn['confidence']:.1f}%). "
                            "You can confirm or override the class below before reporting."
                        )
                elif len(predictions) == 1:
                    model_label, res = next(iter(predictions.items()))
                    render_prediction_card(model_label, res)

        st.divider()
        st.subheader("3. GPS Placement & Submit Road Report (20 m Clustering)")

        default_model = (
            "Attention CNN (ResNet18+SE)"
            if "Attention CNN (ResNet18+SE)" in predictions
            else (next(iter(predictions.keys())) if predictions else "Manual Entry")
        )
        default_class = (
            str(predictions[default_model]["predicted_class"])
            if default_model in predictions
            else CLASS_NAMES[0]
        )
        default_conf = (
            float(predictions[default_model]["confidence"])
            if default_model in predictions
            else 0.0
        )

        st.session_state.setdefault("picked_lat", 23.810300)
        st.session_state.setdefault("picked_lon", 90.412500)
        st.session_state.setdefault("gps_source", "Default (Dhaka)")

        st.caption(
            f"Current GPS source: **{st.session_state['gps_source']}** — "
            "click anywhere on the map below to move the pin, or type coordinates directly."
        )
        picker_map = build_location_picker_map(
            float(st.session_state["picked_lat"]),
            float(st.session_state["picked_lon"]),
            label=f"Detected: {default_class}",
        )
        map_click = st_folium(
            picker_map,
            width=None,
            height=280,
            key="gps_picker_map",
            returned_objects=["last_clicked"],
        )
        if map_click and map_click.get("last_clicked"):
            clicked_lat = round(float(map_click["last_clicked"]["lat"]), 6)
            clicked_lon = round(float(map_click["last_clicked"]["lng"]), 6)
            if (
                clicked_lat != st.session_state["picked_lat"]
                or clicked_lon != st.session_state["picked_lon"]
            ):
                st.session_state["picked_lat"] = clicked_lat
                st.session_state["picked_lon"] = clicked_lon
                st.session_state["gps_source"] = "Map Click"
                st.rerun()

        with st.form("report_form", clear_on_submit=False):
            f1, f2, f3 = st.columns(3)
            with f1:
                report_class = st.selectbox(
                    "Road Condition Class (Main Problem)",
                    options=CLASS_NAMES,
                    index=CLASS_NAMES.index(default_class),
                )
            with f2:
                latitude = st.number_input(
                    "Latitude",
                    min_value=-90.0,
                    max_value=90.0,
                    value=float(st.session_state["picked_lat"]),
                    format="%.6f",
                    help="Auto-filled from photo EXIF or map click. Example Dhaka: 23.810300",
                )
            with f3:
                longitude = st.number_input(
                    "Longitude",
                    min_value=-180.0,
                    max_value=180.0,
                    value=float(st.session_state["picked_lon"]),
                    format="%.6f",
                    help="Auto-filled from photo EXIF or map click. Example Dhaka: 90.412500",
                )

            st.caption(f"Selected Problem Summary: **{PROBLEM_DESCRIPTION_MAP.get(report_class, report_class)}**")

            location_name = st.text_input(
                "Location / Road Name (optional)",
                placeholder="e.g., Mirpur-10 Circle, Dhaka or Zindabazar, Sylhet",
            )
            notes = st.text_area(
                "Notes (optional)",
                placeholder="Describe severity, traffic impact, waterlogging, etc.",
                height=80,
            )

            submitted = st.form_submit_button("Submit Road Report", type="primary")
            if submitted:
                clustered, rep_id, new_count, dist_m = save_or_cluster_report(
                    predicted_class=report_class,
                    confidence=default_conf,
                    model_used=default_model,
                    latitude=latitude,
                    longitude=longitude,
                    location_name=location_name,
                    notes=notes,
                )
                if clustered:
                    st.success(
                        f"Clustered with existing report **#{rep_id}** "
                        f"(**{dist_m:.1f} m** away, within 20 m radius). "
                        f"`report_count` incremented to **{new_count}**."
                    )
                else:
                    st.success(
                        f"Saved new report **#{rep_id}** — **{report_class}** "
                        f"(Priority: **{get_priority(report_class)}**, "
                        f"Pin: {MARKER_COLOR_NAME_MAP.get(report_class, 'Blue')})."
                    )

    # --- Tab 2: Interactive Folium map & CSV table ---
    with tab_map:
        all_reports = load_reports()
        filtered = all_reports.copy()
        if not filtered.empty:
            filtered = filtered[
                filtered["class"].isin(selected_classes)
                & filtered["priority"].isin(selected_priorities)
                & (filtered["report_count"] >= int(min_report_count))
            ]

        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Unique Pins (Filtered)", len(filtered))
        m2.metric(
            "Total Citizen Reports",
            int(filtered["report_count"].sum()) if not filtered.empty else 0,
        )
        m3.metric(
            "High Priority Pins",
            int((filtered["priority"] == "High").sum()) if not filtered.empty else 0,
        )
        m4.metric("All Stored Pins", len(all_reports))

        road_map = build_reports_map(filtered)
        st_folium(
            road_map,
            width=None,
            height=520,
            returned_objects=[],
        )

        st.subheader("Reported Incidents Table")
        if filtered.empty:
            st.info(
                "No reports match the current filters yet. Submit a road report in the "
                "'Classify & Report Road' tab to populate the map and CSV database."
            )
        else:
            st.dataframe(
                filtered.sort_values(
                    by=["report_count", "last_reported_at"], ascending=[False, False]
                ),
                use_container_width=True,
                hide_index=True,
            )

        csv_bytes = filtered.to_csv(index=False).encode("utf-8")
        st.download_button(
            label="Download Filtered Reports (CSV)",
            data=csv_bytes,
            file_name="smartroad_reports.csv",
            mime="text/csv",
            disabled=filtered.empty,
        )


if __name__ == "__main__":
    main()
