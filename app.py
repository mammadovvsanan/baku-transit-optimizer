"""
Baku Transit Optimizer - Streamlit Dashboard

Bunu main.py-daki eyni mentiqin ustunde qurdum, sadece indi terminal
yerine brauzerden idare oluna bilir - video yukle, 4 noqte kliklə,
"Analizi baslat" de, gozle.

Ishe salmaq ucun:
    pip install -r requirements.txt
    streamlit run app.py

Qeyd: kalibrasiya hisse-si esl main.py-dakinden bir az fərqlidir, cunki
Streamlit-de OpenCV-nin cv2.setMouseCallback-i islemir (pəncərə yoxdur,
hər sey brauzerdedir). Onun yerine streamlit_image_coordinates paketi
istifade olunur - o da yoxdursa, asagida elle koordinat ile fallback var.
"""

import os
import json
import tempfile
import time

import cv2
import numpy as np
import streamlit as st

try:
    from streamlit_image_coordinates import streamlit_image_coordinates
    HAS_CLICK = True
except ImportError:
    HAS_CLICK = False

from ultralytics import YOLO

# --------------------------------------------------------------------------
# TENZIMLEMELER (main.py ile eyni adlar, elde saxlamaq ucun)
# --------------------------------------------------------------------------
AVERAGE_CAR_WIDTH_M = 1.8
CALIBRATION_SAMPLE_FRAMES = 150

STANDARD_LANE_WIDTH_M = 3.5
BUS_LANE_REQUIRED_M = 3.0
MIN_SAFE_CAR_LANE_M = 2.5
WARPED_SIZE_PX = 600

CALIBRATION_DIR = "calibrations"
os.makedirs(CALIBRATION_DIR, exist_ok=True)

MODEL_PATH = "best.pt"


# --------------------------------------------------------------------------
# YADDAS FUNKSIYALARI (main.py-dan goturulub, deyisiklik yoxdur)
# --------------------------------------------------------------------------
def calibration_file_path(camera_id):
    return os.path.join(CALIBRATION_DIR, f"{camera_id}.json")


def load_calibration(camera_id):
    path = calibration_file_path(camera_id)
    if os.path.exists(path):
        with open(path, "r") as f:
            data = json.load(f)
        return data["points"], data["px_per_meter"]
    return None, None


def save_calibration(camera_id, points, px_per_meter):
    path = calibration_file_path(camera_id)
    with open(path, "w") as f:
        json.dump({"points": points, "px_per_meter": px_per_meter}, f, indent=2)


# --------------------------------------------------------------------------
# MODEL (bir defe yuklensin, her rerun-da yox)
# --------------------------------------------------------------------------
@st.cache_resource
def get_model():
    return YOLO(MODEL_PATH)


# --------------------------------------------------------------------------
# SESSION STATE
# --------------------------------------------------------------------------
if "points" not in st.session_state:
    st.session_state.points = []
if "video_path" not in st.session_state:
    st.session_state.video_path = None
if "results" not in st.session_state:
    st.session_state.results = None


st.set_page_config(page_title="Baku Transit Optimizer", layout="wide")
st.title("🚌 Baku Transit Optimizer")
st.caption("Yol seqmentində avtobus zolağı üçün boşluq var mı — kameradan avtomatik audit")

# --------------------------------------------------------------------------
# SIDEBAR: kamera, video, zolaq sayi
# --------------------------------------------------------------------------
with st.sidebar:
    st.header("Tənzimləmələr")
    camera_id = st.text_input("Kamera ID", value="default_camera")
    lane_count = st.number_input("Bu zonada neçə zolaq var?", min_value=1, max_value=10, value=1, step=1)
    uploaded = st.file_uploader("Video (mp4/mov)", type=["mp4", "mov", "avi"])

    existing_points, existing_scale = load_calibration(camera_id)
    if existing_points is not None:
        st.success(f"'{camera_id}' üçün kalibrasiya tapıldı (px/m = {existing_scale:.1f})")
        if st.button("Bu kalibrasiyanı sil, yenidən seç"):
            os.remove(calibration_file_path(camera_id))
            st.session_state.points = []
            st.rerun()

if uploaded is not None and st.session_state.video_path is None:
    tmp = tempfile.NamedTemporaryFile(delete=False, suffix=".mp4")
    tmp.write(uploaded.read())
    tmp.close()
    st.session_state.video_path = tmp.name

# --------------------------------------------------------------------------
# KALIBRASIYA HISSESI
# --------------------------------------------------------------------------
if st.session_state.video_path is not None:
    cap = cv2.VideoCapture(st.session_state.video_path)
    ret, first_frame = cap.read()
    cap.release()

    if not ret:
        st.error("Video açılmadı, başqa fayl sına.")
        st.stop()

    points, px_per_meter = load_calibration(camera_id)

    if points is None:
        st.subheader("1. Kalibrasiya — 4 nöqtə seç")
        st.write("Ardıcıllıqla: Yaxın-Sol → Yaxın-Sağ → Uzaq-Sağ → Uzaq-Sol "
                 "(yolun düzbucaqlı bir hissəsinin künclərini işarələ).")

        frame_rgb = cv2.cvtColor(first_frame, cv2.COLOR_BGR2RGB)

        if HAS_CLICK:
            labels = ["Yaxın-Sol", "Yaxın-Sağ", "Uzaq-Sağ", "Uzaq-Sol"]
            if len(st.session_state.points) < 4:
                st.info(f"İndi klikləyəcəyin nöqtə: **{labels[len(st.session_state.points)]}**")
                coords = streamlit_image_coordinates(frame_rgb, key=f"click_{len(st.session_state.points)}")
                if coords is not None:
                    pt = (coords["x"], coords["y"])
                    if pt not in st.session_state.points:
                        st.session_state.points.append(pt)
                        st.rerun()
            else:
                st.image(frame_rgb, caption="4 nöqtə seçildi")
                st.write("Seçilən nöqtələr:", st.session_state.points)
                if st.button("Kalibrasiyanı təsdiqlə"):
                    st.session_state.confirmed_points = st.session_state.points
        else:
            # streamlit_image_coordinates yoxdursa, elle daxil et
            st.warning("`streamlit_image_coordinates` quraşdırılmayıb — koordinatları əl ilə yaz "
                       "(`pip install streamlit-image-coordinates` daha rahatdır).")
            st.image(frame_rgb)
            h, w = first_frame.shape[:2]
            cols = st.columns(4)
            manual_pts = []
            labels = ["Yaxın-Sol", "Yaxın-Sağ", "Uzaq-Sağ", "Uzaq-Sol"]
            for i, col in enumerate(cols):
                with col:
                    st.caption(labels[i])
                    x = st.number_input(f"x{i}", 0, w, value=w // 4 if i in (0, 3) else 3 * w // 4, key=f"x{i}")
                    y = st.number_input(f"y{i}", 0, h, value=h - 10 if i in (0, 1) else h // 2, key=f"y{i}")
                    manual_pts.append((x, y))
            if st.button("Bu koordinatlarla davam et"):
                st.session_state.confirmed_points = manual_pts

    if points is None and st.session_state.get("confirmed_points"):
        # Auto-kalibrasiya: ilk CALIBRATION_SAMPLE_FRAMES kadrda 'car' enlerinden miqyas tap
        src_pts = np.array(st.session_state.confirmed_points, dtype=np.float32)
        dst_pts = np.array([
            [0, WARPED_SIZE_PX - 1], [WARPED_SIZE_PX - 1, WARPED_SIZE_PX - 1],
            [WARPED_SIZE_PX - 1, 0], [0, 0],
        ], dtype=np.float32)
        M = cv2.getPerspectiveTransform(src_pts, dst_pts)

        model = get_model()
        cap = cv2.VideoCapture(st.session_state.video_path)
        widths = []
        progress = st.progress(0, text="Avtomatik kalibrasiya — maşın enlərindən miqyas hesablanır...")

        for i in range(CALIBRATION_SAMPLE_FRAMES):
            ret, frame = cap.read()
            if not ret:
                break
            results = model(frame, conf=0.6, classes=[1], verbose=False)  # yalniz 'car'
            for box in results[0].boxes:
                x1, y1, x2, y2 = map(int, box.xyxy[0])
                ground = np.array([[[x1, y2]], [[x2, y2]]], dtype=np.float32)
                warped = cv2.perspectiveTransform(ground, M)
                wx1, wy1 = warped[0][0]
                wx2, wy2 = warped[1][0]
                if 0 <= wx1 <= WARPED_SIZE_PX and 0 <= wx2 <= WARPED_SIZE_PX:
                    widths.append(float(np.hypot(wx2 - wx1, wy2 - wy1)))
            progress.progress((i + 1) / CALIBRATION_SAMPLE_FRAMES)

        cap.release()
        progress.empty()

        if len(widths) < 5:
            st.warning("Kifayət qədər maşın tapılmadı, defolt miqyas istifadə olunur.")
            px_per_meter = WARPED_SIZE_PX / (STANDARD_LANE_WIDTH_M * 4)
        else:
            px_per_meter = float(np.median(widths)) / AVERAGE_CAR_WIDTH_M
            st.success(f"Kalibrasiya tamamlandı — {len(widths)} maşın ölçüsündən "
                       f"px/m = {px_per_meter:.2f}")

        save_calibration(camera_id, st.session_state.confirmed_points, px_per_meter)
        points = st.session_state.confirmed_points
        st.rerun()

    # ----------------------------------------------------------------
    # AUDIT
    # ----------------------------------------------------------------
    if points is not None:
        st.subheader("2. Audit")
        if st.button("▶️ Analizi başlat", type="primary"):
            src_pts = np.array(points, dtype=np.float32)
            dst_pts = np.array([
                [0, WARPED_SIZE_PX - 1], [WARPED_SIZE_PX - 1, WARPED_SIZE_PX - 1],
                [WARPED_SIZE_PX - 1, 0], [0, 0],
            ], dtype=np.float32)
            M = cv2.getPerspectiveTransform(src_pts, dst_pts)
            M_inv = np.linalg.inv(M)

            model = get_model()
            cap = cv2.VideoCapture(st.session_state.video_path)
            total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 1
            fps = cap.get(cv2.CAP_PROP_FPS) or 25
            w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

            out_path = tempfile.NamedTemporaryFile(delete=False, suffix=".mp4").name
            # not: mp4v bezi brauzerlerde acilmaya biler, o zaman ffmpeg ile
            # h264-e konvert etmek lazimdir (terminaldan bir defelik):
            #   ffmpeg -i out.mp4 -vcodec libx264 out_web.mp4
            writer = cv2.VideoWriter(out_path, cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))

            leftover_history = []
            progress = st.progress(0, text="Audit aparılır...")
            frame_i = 0

            while cap.isOpened():
                ret, frame = cap.read()
                if not ret:
                    break
                frame_i += 1

                results = model(frame, conf=0.5, verbose=False)
                annotated = results[0].plot(labels=False, conf=False)

                for box in results[0].boxes:
                    x1, y1, x2, y2 = map(int, box.xyxy[0])
                    ground = np.array([[[x1, y2]], [[x2, y2]]], dtype=np.float32)
                    warped = cv2.perspectiveTransform(ground, M)
                    wx1, wy1 = warped[0][0]
                    wx2, wy2 = warped[1][0]
                    inside = 0 <= wx1 <= WARPED_SIZE_PX and 0 <= wx2 <= WARPED_SIZE_PX
                    vehicle_width_m = np.hypot(wx2 - wx1, wy2 - wy1) / px_per_meter
                    if inside and 0.8 <= vehicle_width_m <= 3.0:
                        leftover_history.append(max(0, STANDARD_LANE_WIDTH_M - vehicle_width_m))

                writer.write(annotated)

                if frame_i % 5 == 0 or frame_i == total_frames:
                    progress.progress(min(frame_i / total_frames, 1.0),
                                       text=f"Audit aparılır... ({frame_i}/{total_frames} kadr)")

            cap.release()
            writer.release()
            progress.empty()

            avg_leftover = sum(leftover_history) / len(leftover_history) if leftover_history else 0
            combined = avg_leftover * lane_count
            feasible = False
            remaining_per_lane = 0
            if leftover_history:
                road_width_m = WARPED_SIZE_PX / px_per_meter
                remaining_per_lane = (road_width_m - BUS_LANE_REQUIRED_M) / lane_count
                feasible = (combined >= BUS_LANE_REQUIRED_M
                            and remaining_per_lane >= MIN_SAFE_CAR_LANE_M)

            # feasible-disa hazir overlay video yaziriq (esl main.py mentiqi)
            overlay_path = None
            if feasible:
                overlay_path = tempfile.NamedTemporaryFile(delete=False, suffix=".mp4").name
                bus_px = BUS_LANE_REQUIRED_M * px_per_meter
                lane_warped = np.array([
                    [WARPED_SIZE_PX - bus_px, WARPED_SIZE_PX], [WARPED_SIZE_PX, WARPED_SIZE_PX],
                    [WARPED_SIZE_PX, 0], [WARPED_SIZE_PX - bus_px, 0],
                ], dtype=np.float32).reshape(-1, 1, 2)
                lane_orig = cv2.perspectiveTransform(lane_warped, M_inv).reshape(-1, 2).astype(np.int32)

                cap2 = cv2.VideoCapture(st.session_state.video_path)
                writer2 = cv2.VideoWriter(overlay_path, cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
                while cap2.isOpened():
                    ret, frame = cap2.read()
                    if not ret:
                        break
                    results = model(frame, conf=0.5, verbose=False)
                    annotated = results[0].plot(labels=False, conf=False)
                    ov = annotated.copy()
                    cv2.fillPoly(ov, [lane_orig], (0, 200, 255))
                    cv2.addWeighted(ov, 0.35, annotated, 0.65, 0, annotated)
                    cv2.polylines(annotated, [lane_orig], True, (0, 200, 255), 2)
                    writer2.write(annotated)
                cap2.release()
                writer2.release()

            st.session_state.results = {
                "leftover_history": leftover_history,
                "avg_leftover": avg_leftover,
                "feasible": feasible,
                "remaining_per_lane": remaining_per_lane,
                "out_path": out_path,
                "overlay_path": overlay_path,
            }

        # ----------------------------------------------------------------
        # NETICELERIN GOSTERILMESI
        # ----------------------------------------------------------------
        if st.session_state.results:
            r = st.session_state.results
            st.divider()
            c1, c2, c3 = st.columns(3)
            c1.metric("Ortalama qalan boşluq", f"{r['avg_leftover']:.2f} m")
            c2.metric("Ölçülən nümunə sayı", len(r["leftover_history"]))
            c3.metric("Zolaq sayı", lane_count)

            if r["feasible"]:
                st.success(f"✅ Avtobus zolağı yaradıla bilər — hər zolaqda "
                           f"{r['remaining_per_lane']:.2f} m minik avtomobili üçün qalır.")
            elif r["leftover_history"]:
                st.error("❌ Mövcud boşluq avtobus zolağı üçün kifayət etmir.")
            else:
                st.warning("Heç bir maşın ölçülmədi — kalibrasiya sahəsini yoxla.")

            if r["leftover_history"]:
                st.line_chart(r["leftover_history"])
                st.caption("Hər ölçülən maşın üçün qalan boşluq (m), zaman ardıcıllığı ilə")

            if r["overlay_path"]:
                st.subheader("Tövsiyə olunan zolaq — overlay")
                st.video(r["overlay_path"])
                with open(r["overlay_path"], "rb") as f:
                    st.download_button("Overlay videonu endir", f, file_name="tovsiyye_overlay.mp4")
