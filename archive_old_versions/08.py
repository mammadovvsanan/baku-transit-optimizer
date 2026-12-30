"""
Faza 5 (v7): Perspektiv-duzeldilmis audit + KALIBRASIYA YADDASI + AUTO-SNAP
(tam duzeldilmis versiya).

Bu versiyada:
- Hough line unpack xetasi duzeldilib (line.flatten() istifade olunur)
- Her klikde, ORIJINAL (qirmizi xac) ve SNAP EDILMIS (yasil deire)
  noqteler CANLI olaraq eyni anda gorunur - aralardaki boz xett ne
  qeder duzelis edildiyini gosterir
- Kalibrasiya, kamera ID-sine gore JSON fayla saxlanilir/yuklenir
- Zolaq bosluk auditi, homografiya ile derinlikden asili olmayan
  dogru metr olcusu ile aparilir
"""

import cv2
import json
import os
import numpy as np
from ultralytics import YOLO

# --------------------------------------------------------------------------
# TENZIMLEMELER
# --------------------------------------------------------------------------
STANDARD_LANE_WIDTH_M = 3.5
BUS_LANE_REQUIRED_M = 3.0
MIN_SAFE_CAR_LANE_M = 2.8
VIDEO_PATH = 'test_video3.mp4'
WARPED_SIZE_PX = 600
SNAP_WINDOW = 40

CALIBRATION_DIR = "calibrations"
os.makedirs(CALIBRATION_DIR, exist_ok=True)


def calibration_file_path(camera_id: str) -> str:
    return os.path.join(CALIBRATION_DIR, f"{camera_id}.json")


def load_calibration(camera_id: str):
    path = calibration_file_path(camera_id)
    if os.path.exists(path):
        with open(path, "r") as f:
            data = json.load(f)
        print(f"\nMovcud kalibrasiya tapildi ve yuklendi: {path}")
        print(f"  Noqteler: {data['points']}")
        print(f"  Real en: {data['real_width_m']} m\n")
        return data["points"], data["real_width_m"]
    return None, None


def save_calibration(camera_id: str, points, real_width_m: float):
    path = calibration_file_path(camera_id)
    with open(path, "w") as f:
        json.dump({"points": points, "real_width_m": real_width_m}, f, indent=2)
    print(f"Kalibrasiya saxlanildi: {path}")


def snap_point_to_nearest_line(frame, click_x, click_y, window=SNAP_WINDOW):
    """
    Klik noqtesi etrafinda kenar askarlama + Hough Line Transform ile
    real xett axtarir, tapilsa kliyi o xette proyeksiya edir (snap).
    Xett tapilmasa, orijinal klik noqtesini qaytarir.
    """
    h, w = frame.shape[:2]
    x1 = max(0, click_x - window)
    y1 = max(0, click_y - window)
    x2 = min(w, click_x + window)
    y2 = min(h, click_y + window)

    roi = frame[y1:y2, x1:x2]
    if roi.size == 0:
        return (click_x, click_y)

    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    edges = cv2.Canny(gray, 50, 150)

    lines = cv2.HoughLinesP(edges, 1, np.pi / 180, threshold=20,
                             minLineLength=15, maxLineGap=5)

    if lines is None or len(lines) == 0:
        print("  (Xebardarliq: yaxinlikda xett tapilmadi, orijinal noqte saxlanildi)")
        return (click_x, click_y)

    local_click = np.array([click_x - x1, click_y - y1])

    best_line = None
    best_dist = float("inf")

    for line in lines:
        lx1, ly1, lx2, ly2 = line.flatten()  # <-- DUZELDILDI (evvel line[0] idi)
        p1 = np.array([lx1, ly1])
        p2 = np.array([lx2, ly2])

        line_vec = p2 - p1
        line_len = np.linalg.norm(line_vec)
        if line_len == 0:
            continue

        t = np.dot(local_click - p1, line_vec) / (line_len ** 2)
        t = max(0, min(1, t))
        closest_point = p1 + t * line_vec
        dist = np.linalg.norm(local_click - closest_point)

        if dist < best_dist:
            best_dist = dist
            best_line = (p1, p2, closest_point)

    if best_line is None or best_dist > window * 0.7:
        print("  (Xebardarliq: uygun xett tapilmadi, orijinal noqte saxlanildi)")
        return (click_x, click_y)

    _, _, snapped_local = best_line
    snapped_x = int(snapped_local[0] + x1)
    snapped_y = int(snapped_local[1] + y1)
    print(f"  -> Snap edildi: ({click_x},{click_y}) -> ({snapped_x},{snapped_y})")
    return (snapped_x, snapped_y)


def run_manual_calibration(first_frame):
    calibration_points = []
    original_clicks = []  # orijinal (snap edilmemis) kliklər - vizual muqayise ucun

    def mouse_callback(event, x, y, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN and len(calibration_points) < 4:
            labels = ["Yaxin-Sol", "Yaxin-Sag", "Uzaq-Sag", "Uzaq-Sol"]
            print(f"{labels[len(calibration_points)]} klik edildi: ({x}, {y})")
            snapped = snap_point_to_nearest_line(first_frame, x, y)
            original_clicks.append((x, y))
            calibration_points.append(snapped)

    print("\n=== KALIBRASIYA (4 NOQTE, AUTO-SNAP AKTIV) ===")
    print("Ardicillqla: 1) Yaxin-Sol  2) Yaxin-Sag  3) Uzaq-Sag  4) Uzaq-Sol")
    print("Her klikden sonra: QIRMIZI XAC = sənin kliyin, YASIL DAIRƏ = duzeldilmis noqte.")
    print("4 noqte de secildikden sonra istenilen duyməyə bas.\n")

    cv2.namedWindow("Kalibrasiya - 4 noqte sec (auto-snap)")
    cv2.setMouseCallback("Kalibrasiya - 4 noqte sec (auto-snap)", mouse_callback)

    while True:
        display_frame = first_frame.copy()

        for i, pt in enumerate(calibration_points):
            orig = original_clicks[i]

            # Orijinal klik - QIRMIZI kicik xac
            cv2.drawMarker(display_frame, orig, (0, 0, 255), cv2.MARKER_TILTED_CROSS, 14, 2)

            # Snap edilmis noqte - YASIL boyuk dairə
            cv2.circle(display_frame, pt, 8, (0, 255, 0), -1)
            cv2.putText(display_frame, str(i + 1), (pt[0] + 12, pt[1]),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)

            # Ikisini birlesdiren nazik xett - ne qeder duzelis edildiyini gosterir
            cv2.line(display_frame, orig, pt, (200, 200, 200), 1)

        if len(calibration_points) >= 2:
            for i in range(len(calibration_points) - 1):
                cv2.line(display_frame, calibration_points[i], calibration_points[i + 1], (0, 255, 255), 2)
        if len(calibration_points) == 4:
            cv2.line(display_frame, calibration_points[3], calibration_points[0], (0, 255, 255), 2)

        cv2.imshow("Kalibrasiya - 4 noqte sec (auto-snap)", display_frame)
        key = cv2.waitKey(1) & 0xFF
        if len(calibration_points) == 4 and key != 255:
            break
        if key == ord('q'):
            print("Kalibrasiya legv edildi.")
            exit()

    cv2.destroyAllWindows()

    try:
        real_width_m = float(input("\nSecdiyin 2 xett arasindaki REAL en nece metrdir? (mes: 2 zolaq x 3.5m = 7.0): "))
    except ValueError:
        print("Kecersiz deyer, defolt 7.0m istifade olunur.")
        real_width_m = 7.0

    return calibration_points, real_width_m


# --------------------------------------------------------------------------
# ADDIM 1: KAMERA ID-SI VE KALIBRASIYA
# --------------------------------------------------------------------------
camera_id = input("Bu videonun kamera ID-sini yaz (mes: 'ganjlik_prospekti_kamera1'): ").strip()
if not camera_id:
    camera_id = "default_camera"

points, real_width_m = load_calibration(camera_id)

cap = cv2.VideoCapture(VIDEO_PATH)
ret, first_frame = cap.read()
if not ret:
    print("Video acilmadi!")
    exit()

if points is None:
    print(f"'{camera_id}' ucun kalibrasiya tapilmadi - el ile kalibrasiya lazimdir.")
    points, real_width_m = run_manual_calibration(first_frame)
    save_calibration(camera_id, points, real_width_m)
else:
    print(f"'{camera_id}' ucun movcud kalibrasiya istifade olunur.")

px_per_meter = WARPED_SIZE_PX / real_width_m

src_pts = np.array(points, dtype=np.float32)
dst_pts = np.array([
    [0, WARPED_SIZE_PX - 1],
    [WARPED_SIZE_PX - 1, WARPED_SIZE_PX - 1],
    [WARPED_SIZE_PX - 1, 0],
    [0, 0],
], dtype=np.float32)

M = cv2.getPerspectiveTransform(src_pts, dst_pts)

# --------------------------------------------------------------------------
# ADDIM 2: MODELI YUKLE VE VIDEONU BASDAN OXU
# --------------------------------------------------------------------------
print("Fine-tuned model yuklenir...")
model = YOLO("best.pt")
print("Model yuklendi! Siniflar:", model.names)

cap.set(cv2.CAP_PROP_POS_FRAMES, 0)

leftover_space_history = []
frame_count = 0

while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        print("Video bitdi!")
        break

    frame_count += 1
    results = model(frame, conf=0.5)
    annotated_frame = results[0].plot()

    frame_leftovers = []
    for box in results[0].boxes:
        x1, y1, x2, y2 = map(int, box.xyxy[0])

        ground_pts = np.array([[[x1, y2]], [[x2, y2]]], dtype=np.float32)
        warped_pts = cv2.perspectiveTransform(ground_pts, M)

        wx1, wy1 = warped_pts[0][0]
        wx2, wy2 = warped_pts[1][0]

        warped_width_px = np.sqrt((wx2 - wx1) ** 2 + (wy2 - wy1) ** 2)
        vehicle_width_m = warped_width_px / px_per_meter

        leftover_m = max(0, STANDARD_LANE_WIDTH_M - vehicle_width_m)
        frame_leftovers.append(leftover_m)
        leftover_space_history.append(leftover_m)

    avg_leftover_so_far = (
        sum(leftover_space_history) / len(leftover_space_history)
        if leftover_space_history else 0
    )

    cv2.putText(annotated_frame, f"Kamera: {camera_id}  |  Kadr: {frame_count}",
                (40, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2)
    cv2.putText(annotated_frame, f"Ortalama qalan bosluq: {avg_leftover_so_far:.2f} m",
                (40, 80), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 255, 255), 2)

    cv2.imshow("Baku Transit Optimizer - Auto-Snap Kalibrasiyali Audit", annotated_frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()

# --------------------------------------------------------------------------
# ADDIM 3: YEKUN NETICE VE TOVSIYYE
# --------------------------------------------------------------------------
if leftover_space_history:
    avg_leftover = sum(leftover_space_history) / len(leftover_space_history)
    min_leftover = min(leftover_space_history)
    max_leftover = max(leftover_space_history)

    print("\n" + "=" * 60)
    print(f"YEKUN ZOLAQ BOSLUQ AUDITI - Kamera: {camera_id}")
    print(f"({len(leftover_space_history)} olçü esasinda)")
    print("=" * 60)
    print(f"Zolaq standart eni:        {STANDARD_LANE_WIDTH_M} m")
    print(f"Ortalama qalan bosluq:     {avg_leftover:.2f} m")
    print(f"Ən az qalan bosluq:        {min_leftover:.2f} m")
    print(f"Ən cox qalan bosluq:       {max_leftover:.2f} m")
    print(f"Avtobus zolağı ucun lazim: {BUS_LANE_REQUIRED_M} m")
    print("-" * 60)

    combined_two_lanes = avg_leftover * 2

    if avg_leftover >= BUS_LANE_REQUIRED_M:
        remaining_for_cars = STANDARD_LANE_WIDTH_M - BUS_LANE_REQUIRED_M
        if remaining_for_cars >= MIN_SAFE_CAR_LANE_M:
            print("TOVSIYYE: BU YOLDA AVTOBUS ZOLAĞI TEHLUKESIZ SEKILDE YARADILA BILER.")
        else:
            print("TOVSIYYE: Bos yer kifayetdir, amma qalan minik-masin zolağı")
            print("minimum tehlukesiz endən azdir - MOVCUD ENI ARTIRMADAN tovsiyye olunmur.")
    elif combined_two_lanes >= BUS_LANE_REQUIRED_M:
        print("TOVSIYYE: Tek zolaq kifayet etmir, 2 qonşu zolağin bosluğu birlikde")
        print("kifayet edir - cuzi daraltma ile avtobus zolağı mumkun ola biler.")
    else:
        print("TOVSIYYE: Movcud bosluq avtobus zolağı ucun KIFAYET ETMIR.")
    print("=" * 60)
else:
    print("Hec bir masin askarlanmadi.")