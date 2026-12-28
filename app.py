
import streamlit as st
import sqlite3
import cv2
import os
import uuid
import subprocess
import imageio_ffmpeg
import plotly.express as px
import pandas as pd
import folium

from streamlit_folium import st_folium
from geopy.geocoders import Nominatim
from pathlib import Path
from ultralytics import YOLO
from database import DB_PATH, create_database

# ==========================================
# PROJECT DIRECTORIES
# ==========================================

BASE_DIR = Path(__file__).resolve().parent

MODEL_PATH = BASE_DIR / "models" / "weights.pt"
UPLOAD_DIR = BASE_DIR / "uploads"
RESULT_DIR = BASE_DIR / "results"

UPLOAD_DIR.mkdir(exist_ok=True)
RESULT_DIR.mkdir(exist_ok=True)

create_database()
# ==========================================
# PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="AI Pothole Detection System",
    page_icon="🚧",
    layout="wide"
)

# ==========================================
# PROFESSIONAL DARK GREEN THEME
# ==========================================

st.markdown("""
<style>

/* Main application background */
.stApp {
    background-color: #101810;
    color: #F3F8EF;
}

/* Main content area */
.block-container {
    padding-top: 2rem;
    padding-bottom: 2rem;
}

/* Sidebar */
section[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #142414, #07130D);
    border-right: 1px solid #344A2B;
}

/* Sidebar text */
section[data-testid="stSidebar"] * {
    color: #E8F5DC;
}

/* Main headings */
h1, h2, h3 {
    color: #D7FF91 !important;
    font-weight: 700;
}

/* Paragraph text */
p, label {
    color: #D5E2D0;
}

/* Metric cards */
div[data-testid="stMetric"] {
    background: linear-gradient(135deg, #263B27, #17251A);
    border: 1px solid #526D3C;
    padding: 22px;
    border-radius: 16px;
    box-shadow: 0 4px 15px rgba(0,0,0,0.25);
}

/* Metric values */
div[data-testid="stMetricValue"] {
    color: #C6FF70;
    font-size: 30px;
    font-weight: bold;
}

/* Buttons */
.stButton > button {
    background: linear-gradient(90deg, #A5E65A, #D2FF80);
    color: #10200E;
    border: none;
    border-radius: 10px;
    font-weight: bold;
    padding: 10px 22px;
}

.stButton > button:hover {
    background: #E0FFAA;
    color: #10200E;
    border: none;
}

/* Input fields */
.stTextInput input,
.stNumberInput input {
    background-color: #1D2C20;
    color: white;
    border: 1px solid #526D3C;
    border-radius: 8px;
}

/* File uploader */
div[data-testid="stFileUploader"] {
    background-color: #1A291C;
    border: 1px dashed #9BCB57;
    border-radius: 14px;
    padding: 15px;
}

/* Dataframes */
div[data-testid="stDataFrame"] {
    border: 1px solid #526D3C;
    border-radius: 12px;
}

/* Dividers */
hr {
    border-color: #40553A;
}

</style>
""", unsafe_allow_html=True)

# ==========================================
# PROFESSIONAL DASHBOARD STYLING
# ==========================================

st.markdown("""
<style>

/* Main background */
.stApp,
[data-testid="stAppViewContainer"],
[data-testid="stMain"] {
    background: #101810 !important;
    color: #F3F8EF !important;
}

[data-testid="stHeader"] {
    background: #101810 !important;
}

[data-testid="stMainBlockContainer"] {
    background: transparent !important;
}

/* Content spacing */
.block-container {
    padding-top: 2rem;
    padding-bottom: 2rem;
}

/* Headings */
h1, h2, h3 {
    color: #164734;
    font-weight: 700;
}

/* Sidebar */
section[data-testid="stSidebar"] {
    background: linear-gradient(
        180deg,
        #123b2b 0%,
        #0d2e22 100%
    );
}

section[data-testid="stSidebar"] * {
    color: white;
}

/* Sidebar navigation */
section[data-testid="stSidebar"]
div[role="radiogroup"] label {
    background-color: rgba(255,255,255,0.06);
    border-radius: 8px;
    padding: 7px 10px;
    margin-bottom: 5px;
}

/* Metric cards */
div[data-testid="stMetric"] {
    background-color: white;
    border: 1px solid #dce8df;
    border-left: 4px solid #238653;
    padding: 18px 20px;
    border-radius: 12px;
    box-shadow: 0 3px 10px rgba(18,59,43,0.06);
}

/* Buttons */
.stButton > button {
    background-color: #176b45;
    color: white;
    border: 1px solid #176b45;
    border-radius: 8px;
    padding: 0.45rem 1rem;
    font-weight: 600;
}

.stButton > button:hover {
    background-color: #105536;
    color: white;
    border-color: #105536;
}

/* Input fields */
.stTextInput input,
.stNumberInput input {
    border-radius: 8px;
}

/* Data tables */
div[data-testid="stDataFrame"] {
    border: 1px solid #dce8df;
    border-radius: 10px;
    overflow: hidden;
}

/* Alerts */
div[data-testid="stAlert"] {
    border-radius: 10px;
}

/* Dividers */
hr {
    border-color: #dce8df;
}

/* Force all Streamlit status messages to dark green */
div[data-testid="stAlert"],
div[data-testid="stAlert"] > div,
div[data-testid="stAlert"] [data-testid="stMarkdownContainer"] {
    background-color: #1D2C20 !important;
    color: #D7FF91 !important;
    border-color: #526D3C !important;
}

/* Success message styling */
div[data-testid="stAlert"][kind="success"] {
    background-color: #1D2C20 !important;
}

/* Status message text */
div[data-testid="stAlert"] p {
    color: #D7FF91 !important;
}

/* Premium KPI card styling */
div[data-testid="stMetric"] {
    background: linear-gradient(135deg, #253B26, #142318) !important;
    border: 1px solid #668C45 !important;
    border-radius: 16px !important;
    padding: 25px 20px !important;
    min-height: 115px;
    box-shadow: 0 5px 18px rgba(0, 0, 0, 0.25);
}

/* KPI labels */
div[data-testid="stMetricLabel"] {
    color: #DCEBCF !important;
}

/* KPI values */
div[data-testid="stMetricValue"] {
    color: #C8FF78 !important;
    font-size: 32px !important;
    font-weight: 700 !important;
}

/* Dark theme for detection history tables */
div[data-testid="stDataFrame"] {
    background-color: #17251A !important;
    border: 1px solid #526D3C !important;
    border-radius: 12px !important;
    overflow: hidden;
}

/* Table text and background */
div[data-testid="stDataFrame"] iframe {
    background-color: #17251A !important;
}

/* Table toolbar */
div[data-testid="stDataFrame"] button {
    color: #D7FF91 !important;
}
</style>
""", unsafe_allow_html=True)
# ==========================================
# LOAD YOLO MODEL
# ==========================================

@st.cache_resource
def load_model():

    return YOLO(str(MODEL_PATH))


# ==========================================
# DATABASE STATISTICS
# ==========================================

def get_dashboard_data():

    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()

    # Total potholes
    cursor.execute("""
        SELECT COALESCE(SUM(pothole_count), 0)
        FROM detections
    """)

    total = cursor.fetchone()[0]

    # Total images
    cursor.execute("""
        SELECT COUNT(*)
        FROM detections
        WHERE LOWER(filename) LIKE '%.jpg'
        OR LOWER(filename) LIKE '%.jpeg'
        OR LOWER(filename) LIKE '%.png'
    """)

    images = cursor.fetchone()[0]

    # Total videos
    cursor.execute("""
        SELECT COUNT(*)
        FROM detections
        WHERE LOWER(filename) LIKE '%.mp4'
        OR LOWER(filename) LIKE '%.avi'
        OR LOWER(filename) LIKE '%.mov'
    """)

    videos = cursor.fetchone()[0]

    conn.close()

    return total, images, videos


# ==========================================
# SAVE DETECTION INFORMATION
# ==========================================

def save_detection(filename, count, confidence, result_image):

    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()

    cursor.execute("""
        INSERT INTO detections
        (
            filename,
            pothole_count,
            confidence,
            latitude,
            longitude,
            result_image
        )
        VALUES (?, ?, ?, ?, ?, ?)
    """, (
        filename,
        count,
        confidence,
        None,
        None,
        str(result_image)
    ))

    conn.commit()
    conn.close()
    # ==========================================
# SIDEBAR NAVIGATION
# ==========================================

st.sidebar.title("🚧 Navigation")

st.sidebar.markdown(
    "### AI Pothole Detection"
)

page = st.sidebar.radio(
    "Select Page",
    [
        "Dashboard",
        "Image Detection",
        "Video Detection",
        "Pothole Map",
        "About"
    ]
)


# ==========================================
# MAIN HEADING
# ==========================================

st.title("🚧 AI-Based Pothole Detection System")

st.caption(
    "Smart Road Monitoring and Pothole Detection"
)

st.divider()
# ==========================================
# DASHBOARD
# ==========================================

if page == "Dashboard":

    st.header("Dashboard Overview")

    st.caption(
        "Real-time road monitoring and pothole analytics"
    )

    # Retrieve statistics from SQLite
    total, images, videos = get_dashboard_data()

    # KPI CARDS
    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Total Potholes Detected",
        total
    )

    col2.metric(
        "Images Processed",
        images
    )

    col3.metric(
        "Videos Processed",
        videos
    )

    st.divider()

    # SYSTEM STATUS
    st.subheader("System Status")

    st.success(
        "AI Pothole Detection System is Running"
    )

    st.divider()

    # RETRIEVE DETECTION HISTORY
    conn = sqlite3.connect(DB_PATH)

    history = pd.read_sql_query("""
        SELECT
            filename,
            pothole_count,
            confidence,
            detection_date
        FROM detections
        ORDER BY id DESC
    """, conn)

    conn.close()

    # ANALYTICS
    st.subheader("Detection Analytics")

    if not history.empty:

        col1, col2 = st.columns(2)

        # BAR CHART
        with col1:

            st.markdown("### Potholes per Detection")

            chart_data = history.head(10).copy()

            chart_data["Detection"] = (
                chart_data["filename"].astype(str)
            )

            fig1 = px.bar(
                chart_data,
                x="Detection",
                y="pothole_count",
                title="Pothole Detection Count",
                labels={
                    "pothole_count": "Potholes",
                    "Detection": "File"
                },
                color="pothole_count",
                color_continuous_scale="Greens"
            )

            fig1.update_layout(
                template="plotly_white",
                showlegend=False,
                xaxis_tickangle=-30,
                margin=dict(
                    l=20,
                    r=20,
                    t=55,
                    b=70
                ),
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)",
                font=dict(color="#20352b")
            )

            st.plotly_chart(
                fig1,
                use_container_width=True
            )

        # PIE CHART
        with col2:

            st.markdown("### Processing Overview")

            fig2 = px.pie(
                names=["Images", "Videos"],
                values=[images, videos],
                hole=0.55,
                title="Processed Files"
            )

            fig2.update_layout(
                template="plotly_dark",
                margin=dict(
                    l=20,
                    r=20,
                    t=55,
                    b=20
                ),
                paper_bgcolor="#17251A",
                plot_bgcolor="#17251A",
                font=dict(color="#20352b")
            )

            st.plotly_chart(
                fig2,
                use_container_width=True
            )

        st.divider()

        # RECENT HISTORY
        st.subheader("Recent Detection History")

        st.dataframe(
            history.head(10),
            width="stretch",
            hide_index=True
        )

    else:

        st.info(
            "No detection records available yet."
        )

    st.divider()

    # PROJECT INFORMATION
    st.subheader("Project Information")

    st.write(
        "The AI-Based Pothole Detection System uses "
        "YOLOv11n, OpenCV, Streamlit and SQLite "
        "to detect and monitor potholes from road "
        "images and videos."
    )
    # ==========================================
# IMAGE DETECTION
# ==========================================

elif page == "Image Detection":

    st.header("Image-Based Pothole Detection")

    st.write(
        "Upload a road image to detect potholes using YOLOv11n."
    )

    uploaded_file = st.file_uploader(
        "Upload Road Image",
        type=["jpg", "jpeg", "png"]
    )

    if uploaded_file is not None:

        st.image(
            uploaded_file,
            caption="Uploaded Road Image",
            use_container_width=True
        )

        if st.button(
            "Detect Potholes",
            type="primary"
        ):

            with st.spinner("Detecting potholes..."):

                unique_id = uuid.uuid4().hex[:8]

                input_path = UPLOAD_DIR / (
                    unique_id + "_" + uploaded_file.name
                )

                with open(input_path, "wb") as f:
                    f.write(uploaded_file.getbuffer())

                # Load YOLOv11n model
                model = load_model()

                results = model.predict(
                    source=str(input_path),
                    conf=0.50,
                    verbose=False
                )

                result = results[0]

                annotated_image = result.orig_img.copy()

                confidence_values = []

                # Draw bounding boxes
                for box in result.boxes:

                    x1, y1, x2, y2 = map(
                        int,
                        box.xyxy[0]
                    )

                    confidence = float(box.conf[0])

                    confidence_values.append(confidence)

                    cv2.rectangle(
                        annotated_image,
                        (x1, y1),
                        (x2, y2),
                        (0, 255, 0),
                        3
                    )

                    label = f"Pothole {confidence:.2f}"

                    cv2.putText(
                        annotated_image,
                        label,
                        (x1, max(y1 - 10, 25)),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.8,
                        (0, 255, 0),
                        2
                    )

                # Calculate detection results
                pothole_count = len(result.boxes)

                avg_confidence = (
                    sum(confidence_values) / len(confidence_values)
                    if confidence_values
                    else None
                )

                # Save result image
                output_path = RESULT_DIR / (
                    "detected_" + unique_id + ".jpg"
                )

                cv2.imwrite(
                    str(output_path),
                    annotated_image
                )

                # Save information in SQLite
                save_detection(
                    uploaded_file.name,
                    pothole_count,
                    avg_confidence,
                    output_path
                )

                st.success(
                    "Pothole detection completed successfully!"
                )

                st.subheader("Detection Results")

                col1, col2 = st.columns(2)

                col1.metric(
                    "Total Potholes Detected",
                    pothole_count
                )

                col2.metric(
                    "Average Confidence",
                    f"{avg_confidence:.2f}"
                    if avg_confidence is not None
                    else "N/A"
                )

                # Convert BGR to RGB
                display_image = cv2.cvtColor(
                    annotated_image,
                    cv2.COLOR_BGR2RGB
                )

                st.image(
                    display_image,
                    caption="Detected Potholes",
                    use_container_width=True
                )

                st.success(
                    f"Result saved at: {output_path}"
                )
                # ==========================================
# VIDEO DETECTION
# ==========================================

elif page == "Video Detection":

    st.header("Video-Based Pothole Detection")

    st.write(
        "Upload a road video to detect potholes using YOLOv11n."
    )

    uploaded_video = st.file_uploader(
        "Upload Road Video",
        type=["mp4", "avi", "mov"]
    )

    if uploaded_video is not None:

        st.subheader("Original Video")

        st.video(uploaded_video)

        if st.button(
            "Detect Potholes in Video",
            type="primary"
        ):

            with st.spinner(
                "Processing video... Please wait."
            ):

                unique_id = uuid.uuid4().hex[:8]

                # Save uploaded video
                input_path = UPLOAD_DIR / (
                    unique_id + "_" + uploaded_video.name
                )

                with open(input_path, "wb") as f:
                    f.write(uploaded_video.getbuffer())

                # Open video
                cap = cv2.VideoCapture(str(input_path))

                if not cap.isOpened():

                    st.error("Unable to open video.")

                else:

                    fps = cap.get(cv2.CAP_PROP_FPS)

                    if fps <= 0:
                        fps = 25

                    width = int(
                        cap.get(cv2.CAP_PROP_FRAME_WIDTH)
                    )

                    height = int(
                        cap.get(cv2.CAP_PROP_FRAME_HEIGHT)
                    )

                    total_frames = int(
                        cap.get(cv2.CAP_PROP_FRAME_COUNT)
                    )

                    # Temporary AVI output
                    temp_video_path = RESULT_DIR / (
                        "temp_video_" + unique_id + ".avi"
                    )

                    # Final MP4 output
                    output_path = RESULT_DIR / (
                        "detected_video_" + unique_id + ".mp4"
                    )

                    fourcc = cv2.VideoWriter_fourcc(*"MJPG")

                    writer = cv2.VideoWriter(
                        str(temp_video_path),
                        fourcc,
                        fps,
                        (width, height)
                    )

                    if not writer.isOpened():

                        st.error(
                            "Video writer failed to initialize."
                        )

                        cap.release()
                        st.stop()

                    # Load trained model
                    model = load_model()

                    max_pothole_count = 0
                    confidence_values = []
                    frame_count = 0

                    progress = st.progress(0)

                    # Process every video frame
                    while True:

                        ret, frame = cap.read()

                        if not ret:
                            break

                        results = model.predict(
                            source=frame,
                            conf=0.50,
                            verbose=False
                        )

                        result = results[0]

                        annotated_frame = frame.copy()

                        current_count = len(result.boxes)

                        max_pothole_count = max(
                            max_pothole_count,
                            current_count
                        )

                        # Draw green bounding boxes
                        for box in result.boxes:

                            x1, y1, x2, y2 = map(
                                int,
                                box.xyxy[0]
                            )

                            confidence = float(box.conf[0])

                            confidence_values.append(confidence)

                            cv2.rectangle(
                                annotated_frame,
                                (x1, y1),
                                (x2, y2),
                                (0, 255, 0),
                                3
                            )

                            label = f"Pothole {confidence:.2f}"

                            cv2.putText(
                                annotated_frame,
                                label,
                                (x1, max(y1 - 10, 25)),
                                cv2.FONT_HERSHEY_SIMPLEX,
                                0.8,
                                (0, 255, 0),
                                2
                            )

                        writer.write(annotated_frame)

                        frame_count += 1

                        if total_frames > 0:

                            progress.progress(
                                min(
                                    frame_count / total_frames,
                                    1.0
                                )
                            )

                    # Release video resources
                    cap.release()
                    writer.release()

                    progress.empty()

                    # Check processed video
                    if (
                        not temp_video_path.exists()
                        or temp_video_path.stat().st_size == 0
                        or frame_count == 0
                    ):

                        st.error(
                            "No processed video frames were saved."
                        )

                        st.stop()

                    # Convert AVI to browser-compatible MP4
                    try:

                        ffmpeg_path = imageio_ffmpeg.get_ffmpeg_exe()

                        command = [
                            ffmpeg_path,
                            "-y",
                            "-i", str(temp_video_path),
                            "-c:v", "libx264",
                            "-pix_fmt", "yuv420p",
                            "-movflags", "+faststart",
                            "-an",
                            str(output_path)
                        ]

                        subprocess.run(
                            command,
                            check=True,
                            capture_output=True,
                            text=True
                        )

                    except subprocess.CalledProcessError as e:

                        st.error("Video conversion failed.")

                        st.code(e.stderr[-2000:])

                        st.stop()

                    # Remove temporary AVI
                    temp_video_path.unlink(missing_ok=True)

                    # Check final video
                    if (
                        not output_path.exists()
                        or output_path.stat().st_size == 0
                    ):

                        st.error(
                            "Final processed video is empty."
                        )

                        st.stop()

                    # Calculate average confidence
                    avg_confidence = (
                        sum(confidence_values)
                        / len(confidence_values)
                        if confidence_values
                        else None
                    )

                    # Save results in SQLite
                    save_detection(
                        uploaded_video.name,
                        max_pothole_count,
                        avg_confidence,
                        output_path
                    )

                    # Display results
                    st.success(
                        "Video pothole detection completed successfully!"
                    )

                    st.subheader("Video Detection Results")

                    col1, col2, col3 = st.columns(3)

                    col1.metric(
                        "Maximum Potholes in One Frame",
                        max_pothole_count
                    )

                    col2.metric(
                        "Frames Processed",
                        frame_count
                    )

                    col3.metric(
                        "Average Confidence",
                        f"{avg_confidence:.2f}"
                        if avg_confidence is not None
                        else "N/A"
                    )

                    st.divider()

                    st.subheader("Processed Video")

                    st.video(
                        output_path.read_bytes(),
                        format="video/mp4"
                    )

                    st.success(
                        f"Processed video saved at: {output_path}"
                    )
                    # ==========================================
# POTHOLE MAP
# ==========================================

elif page == "Pothole Map":

    st.header("🗺️ Pothole Location Map")

    st.write(
        "Search for a location or enter coordinates "
        "to find pothole locations."
    )

    # ======================================
    # LOCATION SEARCH
    # ======================================

    st.subheader("🔍 Search Location")

    search_location = st.text_input(
        "Enter village, road, area or landmark",
        placeholder="Example: Holalu, Mandya, Karnataka"
    )

    if st.button("Search Location"):

        if search_location.strip():

            try:

                geolocator = Nominatim(
                    user_agent="ai_pothole_detection_system"
                )

                result = geolocator.geocode(
                    search_location,
                    timeout=10
                )

                if result:

                    st.session_state.map_lat = result.latitude
                    st.session_state.map_lon = result.longitude
                    st.session_state.map_zoom = 15

                    st.success(
                        f"Location found: {result.address}"
                    )

                else:

                    st.error(
                        "Location not found. Try another search."
                    )

            except Exception as e:

                st.error(
                    f"Location search failed: {e}"
                )

    # ======================================
    # MANUAL COORDINATES
    # ======================================

    st.subheader("📍 Enter Latitude and Longitude")

    col1, col2 = st.columns(2)

    with col1:

        manual_lat = st.number_input(
            "Latitude",
            value=12.000000,
            format="%.6f"
        )

    with col2:

        manual_lon = st.number_input(
            "Longitude",
            value=76.000000,
            format="%.6f"
        )

    if st.button("Go To Coordinates"):

        if (
            -90 <= manual_lat <= 90
            and -180 <= manual_lon <= 180
        ):

            st.session_state.map_lat = manual_lat
            st.session_state.map_lon = manual_lon
            st.session_state.map_zoom = 17

        else:

            st.error(
                "Please enter valid coordinates."
            )

    # ======================================
    # DEFAULT MAP LOCATION
    # ======================================

    if "map_lat" not in st.session_state:

        st.session_state.map_lat = 20.5937
        st.session_state.map_lon = 78.9629
        st.session_state.map_zoom = 5

    # ======================================
    # RETRIEVE DETECTIONS FROM SQLITE
    # ======================================

    conn = sqlite3.connect(DB_PATH)

    detections = conn.execute("""
        SELECT
            id,
            filename,
            pothole_count,
            latitude,
            longitude
        FROM detections
        ORDER BY id DESC
    """).fetchall()

    saved_locations = conn.execute("""
        SELECT
            id,
            filename,
            pothole_count,
            latitude,
            longitude
        FROM detections
        WHERE latitude IS NOT NULL
        AND longitude IS NOT NULL
    """).fetchall()

    conn.close()

    # ======================================
    # CREATE OPENSTREETMAP
    # ======================================

    pothole_map = folium.Map(
        location=[
            st.session_state.map_lat,
            st.session_state.map_lon
        ],
        zoom_start=st.session_state.map_zoom,
        tiles="OpenStreetMap"
    )

    # ======================================
    # DISPLAY SAVED POTHOLE MARKERS
    # ======================================

    for location in saved_locations:

        folium.Marker(
            location=[
                location[3],
                location[4]
            ],
            popup=(
                f"Detection ID: {location[0]}<br>"
                f"File: {location[1]}<br>"
                f"Potholes: {location[2]}"
            ),
            tooltip="Saved Pothole Location",
            icon=folium.Icon(
                color="red",
                icon="warning-sign"
            )
        ).add_to(pothole_map)

    # ======================================
    # DISPLAY INTERACTIVE MAP
    # ======================================

    st.subheader("🗺️ Interactive Pothole Map")

    map_data = st_folium(
        pothole_map,
        width=None,
        height=500,
        returned_objects=["last_clicked"],
        key="pothole_location_map"
    )

    # ======================================
    # MANUAL LOCATION SELECTION
    # ======================================

    clicked_location = (
        map_data.get("last_clicked")
        if map_data else None
    )

    if clicked_location:

        latitude = clicked_location["lat"]
        longitude = clicked_location["lng"]

        st.success(
            "Location selected successfully!"
        )

        col1, col2 = st.columns(2)

        col1.metric(
            "Latitude",
            f"{latitude:.6f}"
        )

        col2.metric(
            "Longitude",
            f"{longitude:.6f}"
        )

        if detections:

            detection_options = {
                row[0]: row for row in detections
            }

            selected_id = st.selectbox(
                "Select Detection Record",
                options=list(detection_options.keys()),
                format_func=lambda x: (
                    f"ID {x} - "
                    f"{detection_options[x][1]} "
                    f"({detection_options[x][2]} potholes)"
                )
            )

            if st.button(
                "Save Pothole Location",
                type="primary"
            ):

                conn = sqlite3.connect(DB_PATH)

                conn.execute("""
                    UPDATE detections
                    SET latitude = ?,
                        longitude = ?
                    WHERE id = ?
                """, (
                    latitude,
                    longitude,
                    selected_id
                ))

                conn.commit()
                conn.close()

                st.success(
                    "Location saved successfully!"
                )

                st.rerun()

        else:

            st.info(
                "Detect potholes first."
            )

    # ======================================
    # SAVED LOCATIONS TABLE
    # ======================================

    st.divider()

    st.subheader("📌 Saved Pothole Locations")

    if saved_locations:

        location_rows = [
            {
                "Detection ID": row[0],
                "Filename": row[1],
                "Potholes": row[2],
                "Latitude": row[3],
                "Longitude": row[4]
            }
            for row in saved_locations
        ]

        st.dataframe(
            location_rows,
            use_container_width=True,
            hide_index=True
        )

    else:

        st.info(
            "No pothole locations saved yet."
        )
        # ==========================================
# ABOUT
# ==========================================

elif page == "About":

    st.header("About the Project")

    st.subheader(
        "🚧 AI-Based Pothole Detection System"
    )

    st.write("""
    The AI-Based Pothole Detection System is designed
    to identify potholes on roads using artificial
    intelligence and computer vision.

    The system processes uploaded road images and
    videos using a trained YOLOv11n model.

    Detection results are stored in an SQLite database
    and displayed through an interactive Streamlit
    dashboard.
    """)

    st.divider()

    st.subheader("Technologies Used")

    technologies = {
        "Programming Language": "Python",
        "Object Detection": "YOLOv11n",
        "Image Processing": "OpenCV",
        "Web Framework": "Streamlit",
        "Database": "SQLite",
        "Interactive Map": "Leaflet.js",
        "Map Provider": "OpenStreetMap",
        "Location Search": "Nominatim",
        "Data Visualization": "Plotly"
    }

    for technology, description in technologies.items():

        st.write(
            f"**{technology}:** {description}"
        )

    st.divider()

    st.subheader("Project Objectives")

    st.markdown("""
    - Detect potholes from road images.
    - Detect potholes from road videos.
    - Display detection results with bounding boxes.
    - Store detection information in SQLite.
    - Provide an interactive road location map.
    - Support improved road monitoring.
    """)

    st.divider()

    st.success(
        "Developed for intelligent road monitoring."
    )