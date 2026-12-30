"""
Faza 5 (v4): Perspektiv-duzeldilmis zolaq bosluq auditi - HOMOGRAFIYA ile.

Evvelki versiyanin problemi: tek xett kalibrasiyasi yalniz O DERINLIKDE
duzgun idi - kameraya yaxin/uzaq masinlar ucun piksel/metr nisbeti
FERQLI olduğu ucun neticeler yanlis cixirdi.

Bu versiyada: 4 noqte secilir (yolun real dunyada DUZBUCAQLI olan bir
sahesinin 4 kunci - iki paralel xett, biri yaxin, biri uzaq), ve
cv2.getPerspectiveTransform ile "bird's eye view" (yuxaridan baxis)
transformasiyasi qurulur. Bu transformasiyada, kadrin HEC BIR
yerinde piksel/metr nisbeti deyismir - derinlikden asili olmayan
DOGRU olcu alinir.

MUHUM: yolun UZUNLUĞUNU bilmek lazim DEYIL - yalniz ENINI (neçe
zolaq x zolaq eni) bilmek kifayetdir, cunki bizi yalniz ÜFÜQI
(en) olculer maraqlandirir.
"""

import cv2
import numpy as np
from ultralytics import YOLO

# --------------------------------------------------------------------------
# TENZIMLEMELER
# --------------------------------------------------------------------------
STANDARD_LANE_WIDTH_M = 3.5
BUS_LANE_REQUIRED_M = 3.0
MIN_SAFE_CAR_LANE_M = 2.8
VIDEO_PATH = 'test_video3.mp4'
WARPED_SIZE_PX = 600  # warp edilmis (bird's eye) sekil ucun kenar olcusu (piksel)

# --------------------------------------------------------------------------
# ADDIM 1: 4 NOQTE SECIMI (real dunyada duzbucaqli olan bir saheni isarele)
# --------------------------------------------------------------------------
calibration_points = []

def mouse_callback(event, x, y, flags, param):
    if event == cv2.EVENT_LBUTTONDOWN and len(calibration_points) < 4:
        calibration_points.append((x, y))
        labels = ["Yaxin-Sol", "Yaxin-Sag", "Uzaq-Sag", "Uzaq-Sol"]
        print(f"{labels[len(calibration_points)-1]} secildi: ({x}, {y})")

cap = cv2.VideoCapture(VIDEO_PATH)
ret, first_frame = cap.read()
if not ret:
    print("Video acilmadi!")
    exit()

print("\n=== KALIBRASIYA (4 NOQTE) ===")
print("Bu ardicillqla 4 noqteye klik et:")
print("  1) Yaxin-Sol  (kameraya yaxin xettin sol kenari)")
print("  2) Yaxin-Sag  (eyni xettin sag kenari)")
print("  3) Uzaq-Sag   (uzaqdaki eyni xettin sag kenari)")
print("  4) Uzaq-Sol   (eyni xettin sol kenari)")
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

if len(calibration_points) != 4:
    print("Kalibrasiya tamamlanmadi!")
    exit()

# --------------------------------------------------------------------------
# ADDIM 2: REAL ENI SOR VE HOMOGRAFIYA QUR
# --------------------------------------------------------------------------
try:
    real_width_m = float(input("\nSecdiyin 2 xett arasindaki REAL en nece metrdir? (mes: 2 zolaq x 3.5m = 7.0): "))
except ValueError:
    print("Kecersiz deyer, defolt 7.0m istifade olunur.")
    real_width_m = 7.0

px_per_meter = WARPED_SIZE_PX / real_width_m
print(f"Kalibrasiya: {real_width_m}m -> {WARPED_SIZE_PX}px (1m = {px_per_meter:.1f}px)")

src_pts = np.array(calibration_points, dtype=np.float32)
# dst: yaxin-sol -> asagi-sol, yaxin-sag -> asagi-sag, uzaq-sag -> yuxari-sag, uzaq-sol -> yuxari-sol
dst_pts = np.array([
    [0, WARPED_SIZE_PX - 1],
    [WARPED_SIZE_PX - 1, WARPED_SIZE_PX - 1],
    [WARPED_SIZE_PX - 1, 0],
    [0, 0],
], dtype=np.float32)

M = cv2.getPerspectiveTransform(src_pts, dst_pts)
print("Homografiya matrisi hesablandi.\n")

# --------------------------------------------------------------------------
# ADDIM 3: MODELI YUKLE VE VIDEONU BASDAN OXU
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

        # Masinin YERLE TOXUNDUĞU (asagi) kenarinin iki noqtesini
        # homografiya ile "bird's eye" fezaya cevir
        ground_pts = np.array([[[x1, y2]], [[x2, y2]]], dtype=np.float32)
        warped_pts = cv2.perspectiveTransform(ground_pts, M)

        wx1, wy1 = warped_pts[0][0]
        wx2, wy2 = warped_pts[1][0]

        # Warp edilmis fezada iki noqte arasindaki HEQIQI mesafe (piksel)
        warped_width_px = np.sqrt((wx2 - wx1) ** 2 + (wy2 - wy1) ** 2)
        vehicle_width_m = warped_width_px / px_per_meter

        leftover_m = max(0, STANDARD_LANE_WIDTH_M - vehicle_width_m)
        frame_leftovers.append(leftover_m)
        leftover_space_history.append(leftover_m)

    avg_leftover_so_far = (
        sum(leftover_space_history) / len(leftover_space_history)
        if leftover_space_history else 0
    )

    cv2.putText(annotated_frame, f"Kadr: {frame_count}  |  Masin (bu kadr): {len(frame_leftovers)}",
                (40, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2)
    cv2.putText(annotated_frame, f"Ortalama qalan bosluq (indiyedek, PERSPEKTIV-DUZELDILMIS): {avg_leftover_so_far:.2f} m",
                (40, 80), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 255, 255), 2)

    cv2.imshow("Baku Transit Optimizer - Perspektiv-Duzeldilmis Audit", annotated_frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()

# --------------------------------------------------------------------------
# ADDIM 4: YEKUN NETICE VE TOVSIYYE
# --------------------------------------------------------------------------
if leftover_space_history:
    avg_leftover = sum(leftover_space_history) / len(leftover_space_history)
    min_leftover = min(leftover_space_history)
    max_leftover = max(leftover_space_history)

    print("\n" + "=" * 60)
    print(f"YEKUN ZOLAQ BOSLUQ AUDITI (perspektiv-duzeldilmis, {len(leftover_space_history)} olçü)")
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
            print(f"TOVSIYYE: Tek zolağin ozunde ortalama {avg_leftover:.2f}m bos yer var -")
            print(f"bu, {BUS_LANE_REQUIRED_M}m teleb olunan avtobus zolağı ucun KIFAYETDIR.")
            print(f"Qalan {remaining_for_cars:.2f}m minimum tehlukesiz endən ({MIN_SAFE_CAR_LANE_M}m) azdir.")
            print("BU YOLDA AVTOBUS ZOLAĞI TEHLUKESIZ SEKILDE YARADILA BILER.")
        else:
            print(f"TOVSIYYE: Bos yer kifayetdir, amma qalan minik-masin zolağı")
            print(f"({remaining_for_cars:.2f}m) minimum tehlukesiz endən azdir.")
            print("MOVCUD ZOLAQ ENISINI ARTIRMADAN tovsiyye olunmur.")
    elif combined_two_lanes >= BUS_LANE_REQUIRED_M:
        print(f"TOVSIYYE: Tek zolaq kifayet etmir, amma 2 qonşu zolağin bosluğu")
        print(f"birlikde ({combined_two_lanes:.2f}m) kifayet edir - 2 zolağin cuzi")
        print("daraldilmasi ile avtobus zolağı mumkun ola biler.")
    else:
        print(f"TOVSIYYE: Movcud bosluq ({avg_leftover:.2f}m/zolaq) avtobus zolağı ucun")
        print("KIFAYET ETMIR. Bu yolda yeni zolaq yaratmaq tovsiyye olunmur.")
    print("=" * 60)
else:
    print("Hec bir masin askarlanmadi.")