"""
Faza 5 (v5): Perspektiv-duzeldilmis audit + KALIBRASIYA YADDASI.

Real dunya tetbiqinde, her kamera SABIT bir yerde qurasdirilir ve
perspektivi deyismir. Bu versiya, her kamera ucun kalibrasiyani BIR
DEFE aparir, neticeni bir JSON fayla saxlayir. Eyni kameradan (eyni
"camera_id"-den) gelecek NOVBETI videolar ucun, kalibrasiya avtomatik
YUKLENIR - sistem her defe yeniden el ile xett cekmeyi teleb etmir.

Bu, layihenin "yalniz bir defelik demo" olmaqdan cixib, "coxlu kamerani
idare ede bilen, real teqbiq oluna bilen sistem" olmasini temin edir.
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

CALIBRATION_DIR = "calibrations"
os.makedirs(CALIBRATION_DIR, exist_ok=True)


def calibration_file_path(camera_id: str) -> str:
    return os.path.join(CALIBRATION_DIR, f"{camera_id}.json")


def load_calibration(camera_id: str):
    """Eger bu kamera ucun evvelceden kalibrasiya varsa, onu yukleyir."""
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


def run_manual_calibration(first_frame):
    """El ile 4 noqte secimi (yalniz kalibrasiya yoxdursa cagirilir)."""
    calibration_points = []

    def mouse_callback(event, x, y, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN and len(calibration_points) < 4:
            calibration_points.append((x, y))
            labels = ["Yaxin-Sol", "Yaxin-Sag", "Uzaq-Sag", "Uzaq-Sol"]
            print(f"{labels[len(calibration_points)-1]} secildi: ({x}, {y})")

    print("\n=== KALIBRASIYA (4 NOQTE) ===")
    print("Ardicillqla: 1) Yaxin-Sol  2) Yaxin-Sag  3) Uzaq-Sag  4) Uzaq-Sol")
    print("4 noqte de secildikden sonra istenilen duyməyə bas.\n")

    cv2.namedWindow("Kalibrasiya - 4 noqte sec")
    cv2.setMouseCallback("Kalibrasiya - 4 noqte sec", mouse_callback)

    while True:
        display_frame = first_frame.copy()
        for i, pt in enumerate(calibration_points):
            cv2.circle(display_frame, pt, 6, (0, 0, 255), -1)
            cv2.putText(display_frame, str(i + 1), (pt[0] + 10, pt[1]),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
        if len(calibration_points) >= 2:
            for i in range(len(calibration_points) - 1):
                cv2.line(display_frame, calibration_points[i], calibration_points[i + 1], (0, 255, 0), 2)
        if len(calibration_points) == 4:
            cv2.line(display_frame, calibration_points[3], calibration_points[0], (0, 255, 0), 2)

        cv2.imshow("Kalibrasiya - 4 noqte sec", display_frame)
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
    print(f"'{camera_id}' ucun movcud kalibrasiya istifade olunur (yeniden xett cekmeye ehtiyac yoxdur).")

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

    cv2.imshow("Baku Transit Optimizer - Kalibrasiya Yaddasli Audit", annotated_frame)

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