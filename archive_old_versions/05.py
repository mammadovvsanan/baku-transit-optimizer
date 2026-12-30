"""
Faza 5 (v3): Zolaq-basina "artiq bosluq" auditi, EL ILE KALIBRASIYA ile.

Mentiq:
1. Videonun ilk kadrinda, siçanla BIR zolağın iki kenarina klik edirsen
   (yeni: yolun ustundeki ag xetlerin arasindaki mesafe).
2. Sistem bu piksel mesafesini, senin verdiyin HEQIQI zolaq eni ile
   (defolt: 3.5 metr - beynelxalq standart) qiyaslayir ve
   "piksel -> metr" cevirme emsalini tapir.
3. Videonun qalaninda, her askarlanan masinin PIKSEL enini bu emsalla
   metre cevirir, zolağin tam eninden (3.5m) çixir -> "bu masinin oz
   zolağinda qalan bos yeri" (metr) tapir.
4. Butun video boyu bunu yiğir, sonda ORTALAMA bos yeri gosterir ve
   bunu standart avtobus zolaği eni (defolt 3.0m) ile muqayise edir:
   - Eger 2 qonşu zolağin ortalama bos yeri cemi >= 3.0m -> 
     "YENI AVTOBUS ZOLAĞI YARADILA BILER" tovsiyyesi verir
"""

import cv2
import numpy as np
from ultralytics import YOLO

# --------------------------------------------------------------------------
# TENZIMLEMELER
# --------------------------------------------------------------------------
STANDARD_LANE_WIDTH_M = 3.5   # beynelxalq standart zolaq eni (metr)
BUS_LANE_REQUIRED_M = 3.0     # avtobus zolağı ucun minimum lazimi en (metr)
VIDEO_PATH = 'test_video3.mp4'
MIN_SAFE_CAR_LANE_M = 2.8   # minik avtomobili ucun minimum tehlukesiz zolaq eni

# --------------------------------------------------------------------------
# ADDIM 1: EL ILE KALIBRASIYA - ILK KADRDA IKI NOQTE SEC
# --------------------------------------------------------------------------
calibration_points = []

def mouse_callback(event, x, y, flags, param):
    if event == cv2.EVENT_LBUTTONDOWN and len(calibration_points) < 2:
        calibration_points.append((x, y))
        print(f"Nöqtə seçildi: ({x}, {y})")

cap = cv2.VideoCapture(VIDEO_PATH)
ret, first_frame = cap.read()
if not ret:
    print("Video açılmadı!")
    exit()

print("\n=== KALIBRASIYA ===")
print("Ekranda görünən kadrda, BIR zolağın SOL kənarına, sonra SAĞ")
print("kənarına klik et (2 nöqtə). Hər iki nöqtəni seçdikdən sonra")
print("istənilən düyməyə bas ki, davam etsin.\n")

cv2.namedWindow("Kalibrasiya - Bir zolagin 2 kenarina klik et")
cv2.setMouseCallback("Kalibrasiya - Bir zolagin 2 kenarina klik et", mouse_callback)

calib_frame = first_frame.copy()
while True:
    display_frame = calib_frame.copy()
    for pt in calibration_points:
        cv2.circle(display_frame, pt, 6, (0, 0, 255), -1)
    if len(calibration_points) == 2:
        cv2.line(display_frame, calibration_points[0], calibration_points[1], (0, 255, 0), 2)

    cv2.imshow("Kalibrasiya - Bir zolagin 2 kenarina klik et", display_frame)
    key = cv2.waitKey(1) & 0xFF
    if len(calibration_points) == 2 and key != 255:
        break
    if key == ord('q'):
        print("Kalibrasiya legv edildi.")
        exit()

cv2.destroyAllWindows()

if len(calibration_points) != 2:
    print("Kalibrasiya tamamlanmadi!")
    exit()

lane_width_px = abs(calibration_points[1][0] - calibration_points[0][0])
if lane_width_px == 0:
    print("XETA: iki noqte eyni yerde - yenidən sınayın.")
    exit()

px_per_meter = lane_width_px / STANDARD_LANE_WIDTH_M
print(f"\nKalibrasiya tamamlandi: {lane_width_px}px = {STANDARD_LANE_WIDTH_M}m")
print(f"1 metr = {px_per_meter:.1f} piksel\n")

# --------------------------------------------------------------------------
# ADDIM 2: MODELI YUKLE VE VIDEONU BASDAN OXU
# --------------------------------------------------------------------------
print("Fine-tuned model yuklenir...")
model = YOLO("best.pt")
print("Model yuklendi! Siniflar:", model.names)

cap.set(cv2.CAP_PROP_POS_FRAMES, 0)

leftover_space_history = []  # her masin ucun "qalan bosluq" (metr)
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
        vehicle_width_px = x2 - x1
        vehicle_width_m = vehicle_width_px / px_per_meter

        leftover_m = STANDARD_LANE_WIDTH_M - vehicle_width_m
        leftover_m = max(0, leftover_m)  # menfi olmasin (masin zolaqdan bomuş cixmasin fərziyyesi)

        frame_leftovers.append(leftover_m)
        leftover_space_history.append(leftover_m)

    avg_leftover_so_far = (
        sum(leftover_space_history) / len(leftover_space_history)
        if leftover_space_history else 0
    )

    cv2.putText(annotated_frame, f"Kadr: {frame_count}  |  Askarlanan masin (bu kadr): {len(frame_leftovers)}",
                (40, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2)
    cv2.putText(annotated_frame, f"Ortalama qalan bosluq (indiyedek): {avg_leftover_so_far:.2f} m",
                (40, 80), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
    cv2.putText(annotated_frame, "(Yekun tovsiyye YALNIZ video bitende verilecek)",
                (40, 120), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 200), 1)

    cv2.imshow("Baku Transit Optimizer - Zolaq Bosluk Auditi", annotated_frame)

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
    print(f"YEKUN ZOLAQ BOSLUQ AUDITI ({len(leftover_space_history)} masin olcusu esasinda)")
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
            print(f"Qalan {remaining_for_cars:.2f}m, minik masinlari ucun minimum tehlukesiz")
            print(f"en olan {MIN_SAFE_CAR_LANE_M}m-i de QARSILAYIR.")
            print("BU YOLDA AVTOBUS ZOLAĞI TEHLUKESIZ SEKILDE YARADILA BILER.")
        else:
            print(f"TOVSIYYE: Bos yer ({avg_leftover:.2f}m) avtobus zolağı ucun kifayetdir,")
            print(f"AMMA bunu ayirsaq, qalan minik-masin zolağı ({remaining_for_cars:.2f}m)")
            print(f"minimum tehlukesiz endən ({MIN_SAFE_CAR_LANE_M}m) az olar.")
            print("MOVCUD ZOLAQ ENISINI ARTIRMADAN avtobus zolağı YARADILMASI TOVSIYYE OLUNMUR.")
    elif combined_two_lanes >= BUS_LANE_REQUIRED_M:
        print(f"TOVSIYYE: Tek zolaq kifayet etmir, amma 2 qonşu zolağin bosluğu")
        print(f"birlikde ({combined_two_lanes:.2f}m) {BUS_LANE_REQUIRED_M}m teleb olunani")
        print("QARSILAYIR. 2 zolağin cuzi daraldilmasi ile avtobus zolağı mumkundur -")
        print(f"amma her iki zolağin da {MIN_SAFE_CAR_LANE_M}m-den az olmadiğini AYRICA yoxlamaq lazimdir.")
    else:
        print(f"TOVSIYYE: Movcud bosluq ({avg_leftover:.2f}m/zolaq) avtobus zolağı ucun")
        print("KIFAYET ETMIR. Bu yolda yeni zolaq yaratmaq tovsiyye olunmur.")
    print("=" * 60)
else:
    print("Hec bir masin askarlanmadi.")