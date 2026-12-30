"""
YENİ VERSİYA: AVTOMATIK KALIBRASIYA (avtomobil enine esaslanan)

Evvelki problem: STANDARD_LANE_WIDTH_M eyni anda HEM kalibrasiya
miqyasini (px_per_meter) HEM DE "hedef zolaq eni" qerarini teyin
edirdi - bu ikisi bir-birine bagli oldugundan, "hedef"i deyisdikce
(3m -> 4m), OLCMENIN OZU de deyisirdi (masin enleri de boyuyurdu).

Bu versiyada, ikisi TAM AYRILIB:
1. KALIBRASIYA: 4 noqte (forma) + avtomobillerin oz REAL enine
   (~1.8m, sabit, elmi istinad) esaslanan AVTOMATIK miqyaslama.
   Bu, artiq HEC bir el ile "zolaq eni" teximinine ehtiyac duymur.
2. HEDEF ZOLAQ ENI (STANDARD_LANE_WIDTH_M): yalniz "bu bosluq
   kifayetdirmi?" QERARINDA istifade olunur, OLCMEYE TESIR ETMIR.
"""

import cv2
import json
import os
import numpy as np
from ultralytics import YOLO


# --------------------------------------------------------------------------
AVERAGE_CAR_WIDTH_M = 1.8      # sabit, elmi istinad - kalibrasiya ucun
CALIBRATION_SAMPLE_FRAMES = 150  # bu qeder kadr, avtomatik kalibrasiya ucun toplanir

STANDARD_LANE_WIDTH_M = 3.5  # YALNIZ qerar (tovsiyye) hesablamasinda istifade olunur
BUS_LANE_REQUIRED_M = 3.0
MIN_SAFE_CAR_LANE_M = 2.5
VIDEO_PATH = 'test_video5.mp4'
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
        print(f"  px_per_meter: {data['px_per_meter']:.2f}\n")
        return data["points"], data["px_per_meter"]
    return None, None


def save_calibration(camera_id: str, points, px_per_meter: float):
    path = calibration_file_path(camera_id)
    with open(path, "w") as f:
        json.dump({"points": points, "px_per_meter": px_per_meter}, f, indent=2)
    print(f"Kalibrasiya saxlanildi: {path}")


def snap_point_to_nearest_line(frame, click_x, click_y, window=SNAP_WINDOW):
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
    lines = cv2.HoughLinesP(edges, 1, np.pi / 180, threshold=20, minLineLength=15, maxLineGap=5)

    if lines is None or len(lines) == 0:
        return (click_x, click_y)

    local_click = np.array([click_x - x1, click_y - y1])
    best_line, best_dist = None, float("inf")

    for line in lines:
        lx1, ly1, lx2, ly2 = line.flatten()
        p1, p2 = np.array([lx1, ly1]), np.array([lx2, ly2])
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
        return (click_x, click_y)

    _, _, snapped_local = best_line
    return (int(snapped_local[0] + x1), int(snapped_local[1] + y1))


def run_point_selection(first_frame):
    """Yalniz 4 noqteni (FORMANI) sec - real en SORUSMUR artiq."""
    calibration_points, original_clicks = [], []

    def mouse_callback(event, x, y, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN and len(calibration_points) < 4:
            labels = ["Yaxin-Sol", "Yaxin-Sag", "Uzaq-Sag", "Uzaq-Sol"]
            print(f"{labels[len(calibration_points)]} klik edildi: ({x}, {y})")
            snapped = snap_point_to_nearest_line(first_frame, x, y)
            original_clicks.append((x, y))
            calibration_points.append(snapped)

    print("\n=== NOQTE SECIMI (4 NOQTE - YALNIZ FORMA) ===")
    print("Ardicillqla: 1) Yaxin-Sol  2) Yaxin-Sag  3) Uzaq-Sag  4) Uzaq-Sol")
    print("QEYD: Uzaq noqteleri UFUQE YAXINLASDIRMA. Real en artiq SORUSULMAYACAQ -")
    print("sistem bunu avtomatik, avtomobillerin oz olcusunden hesablayacaq.\n")

    cv2.namedWindow("Noqte Secimi")
    cv2.setMouseCallback("Noqte Secimi", mouse_callback)

    while True:
        display_frame = first_frame.copy()
        for i, pt in enumerate(calibration_points):
            orig = original_clicks[i]
            cv2.drawMarker(display_frame, orig, (0, 0, 255), cv2.MARKER_TILTED_CROSS, 14, 2)
            cv2.circle(display_frame, pt, 8, (0, 255, 0), -1)
            cv2.putText(display_frame, str(i + 1), (pt[0] + 12, pt[1]),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
            cv2.line(display_frame, orig, pt, (200, 200, 200), 1)
        if len(calibration_points) >= 2:
            for i in range(len(calibration_points) - 1):
                cv2.line(display_frame, calibration_points[i], calibration_points[i + 1], (0, 255, 255), 2)
        if len(calibration_points) == 4:
            cv2.line(display_frame, calibration_points[3], calibration_points[0], (0, 255, 255), 2)

        cv2.imshow("Noqte Secimi", display_frame)
        key = cv2.waitKey(1) & 0xFF
        if len(calibration_points) == 4 and key != 255:
            break
        if key == ord('q'):
            exit()

    cv2.destroyAllWindows()
    return calibration_points



# --------------------------------------------------------------------------
camera_id = input("Kamera ID: ").strip() or "default_camera"
points, px_per_meter = load_calibration(camera_id)

cap = cv2.VideoCapture(VIDEO_PATH)
ret, first_frame = cap.read()
if not ret:
    print("Video acilmadi!")
    exit()

need_auto_calibration = points is None

if points is None:
    points = run_point_selection(first_frame)

src_pts = np.array(points, dtype=np.float32)
# QEYD: dst hele PLACEHOLDER olcudedir (WARPED_SIZE_PX) - real metr YOX,
# sadece "warp vahidi". Real px_per_meter, Addim B-de avtomatik tapilacaq.
dst_pts = np.array([
    [0, WARPED_SIZE_PX - 1],
    [WARPED_SIZE_PX - 1, WARPED_SIZE_PX - 1],
    [WARPED_SIZE_PX - 1, 0],
    [0, 0],
], dtype=np.float32)
M = cv2.getPerspectiveTransform(src_pts, dst_pts)
M_inv = np.linalg.inv(M)

print("Fine-tuned model yuklenir...")
model = YOLO("best.pt")
print("Model yuklendi!\n")


# --------------------------------------------------------------------------
if need_auto_calibration:
    print(f"=== AVTOMATIK KALIBRASIYA: ilk {CALIBRATION_SAMPLE_FRAMES} kadr, "
          f"avtomobil enlerinden miqyas tapilir ===\n")

    warped_widths_sample = []
    calib_frame_count = 0

    while cap.isOpened() and calib_frame_count < CALIBRATION_SAMPLE_FRAMES:
        ret, frame = cap.read()
        if not ret:
            break
        calib_frame_count += 1

        results = model(frame, conf=0.6, classes=[1], verbose=False)  # yalniz 'car' (en sabit referans)

        for box in results[0].boxes:
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            ground_pts = np.array([[[x1, y2]], [[x2, y2]]], dtype=np.float32)
            warped_pts = cv2.perspectiveTransform(ground_pts, M)
            wx1, wy1 = warped_pts[0][0]
            wx2, wy2 = warped_pts[1][0]
            is_inside = (0 <= wx1 <= WARPED_SIZE_PX and 0 <= wx2 <= WARPED_SIZE_PX)
            if is_inside:
                warped_width_px = np.sqrt((wx2 - wx1) ** 2 + (wy2 - wy1) ** 2)
                warped_widths_sample.append(warped_width_px)

    if len(warped_widths_sample) < 5:
        print("XEBERDARLIQ: kifayet qeder avtomobil olculmedi, defolt miqyas istifade olunur.")
        px_per_meter = WARPED_SIZE_PX / (STANDARD_LANE_WIDTH_M * 4)
    else:
        median_warped_width = float(np.median(warped_widths_sample))
        px_per_meter = median_warped_width / AVERAGE_CAR_WIDTH_M
        print(f"Kalibrasiya ucun {len(warped_widths_sample)} avtomobil olcusu istifade edildi.")
        print(f"Median warp-edilmis avtomobil eni: {median_warped_width:.1f}px")
        print(f"Fərziyyə: orta avtomobil eni = {AVERAGE_CAR_WIDTH_M}m")
        print(f"Hesablanan miqyas: px_per_meter = {px_per_meter:.2f}\n")

    save_calibration(camera_id, points, px_per_meter)

    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)

    # Kalibrasiyadan sonra, elave sual (sadece qerar ucun, olcmeye tesir etmir):
try:
    lane_count = int(input("\nSecdiyin zonada NECE ZOLAQ var? (qerar hesablamasi ucun, mes: 5): "))
except ValueError:
    lane_count = 1


# --------------------------------------------------------------------------
print("BOSLUQ AUDITI APARILIR \n")

leftover_space_history = []
frame_count = 0

while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break

    frame_count += 1
    results = model(frame, conf=0.5, verbose=False)
    annotated_frame = results[0].plot(labels=False, conf=False)

    for box in results[0].boxes:
        x1, y1, x2, y2 = map(int, box.xyxy[0])
        ground_pts = np.array([[[x1, y2]], [[x2, y2]]], dtype=np.float32)
        warped_pts = cv2.perspectiveTransform(ground_pts, M)
        wx1, wy1 = warped_pts[0][0]
        wx2, wy2 = warped_pts[1][0]

        is_inside_calibrated_zone = (
            0 <= wx1 <= WARPED_SIZE_PX and 0 <= wx2 <= WARPED_SIZE_PX
        )

        warped_width_px = np.sqrt((wx2 - wx1) ** 2 + (wy2 - wy1) ** 2)
        vehicle_width_m = warped_width_px / px_per_meter

        if is_inside_calibrated_zone and 0.8 <= vehicle_width_m <= 3.0:
            leftover_m = max(0, STANDARD_LANE_WIDTH_M - vehicle_width_m)
            leftover_space_history.append(leftover_m)

    avg_leftover_so_far = (
        sum(leftover_space_history) / len(leftover_space_history)
        if leftover_space_history else 0
    )

    cv2.putText(annotated_frame, f"Kamera: {camera_id} | Kadr: {frame_count}",
                (40, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2)
    cv2.putText(annotated_frame, f"Ortalama bosluq: {avg_leftover_so_far:.2f}m (hedef zolaq: {STANDARD_LANE_WIDTH_M}m)",
                (40, 75), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)

    cv2.imshow("Audit aparilir", annotated_frame)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cv2.destroyAllWindows()
print(f"Audit bitdi ({frame_count} kadr analiz edildi).\n")



# --------------------------------------------------------------------------
bus_lane_feasible = False
avg_leftover = 0
combined_all_lanes = 0

if leftover_space_history:
    avg_leftover = sum(leftover_space_history) / len(leftover_space_history)
    combined_all_lanes = avg_leftover * lane_count

    print("=" * 60)
    print(f"ZOLAQ BOSLUQ AUDITI (px_per_meter = {px_per_meter:.2f}, avtomatik kalibrasiya)")
    print(f"Hedef zolaq eni: {STANDARD_LANE_WIDTH_M} m")
    print(f"Ortalama qalan bosluq: {avg_leftover:.2f} m")
    print(f"Olculen masin sayi: {len(leftover_space_history)} (unikal DEYIL - izlemesiz)")
    print(f"Kadr basina ortalama masin: {len(leftover_space_history)/frame_count:.1f}")
    print("-" * 60)

    road_width_m = WARPED_SIZE_PX / px_per_meter
    remaining_per_lane = (road_width_m - BUS_LANE_REQUIRED_M) / lane_count
    print(f"Olculen yol eni: {road_width_m:.2f} m")

    if combined_all_lanes < BUS_LANE_REQUIRED_M:
        print(f"TOVSIYYE: umumi bosluq ({combined_all_lanes:.2f}m) KIFAYET ETMIR.")
    elif remaining_per_lane < MIN_SAFE_CAR_LANE_M:
        print(f"TOVSIYYE: mumkun deyil, her zolaga {remaining_per_lane:.2f}m qalir.")
    else:
        bus_lane_feasible = True
        print(f"TOVSIYYE: avtobus zolagi mumkundur, her zolaga {remaining_per_lane:.2f}m qalir.")
    print("=" * 60 + "\n")
else:
    print("Hec bir masin askarlanmadi.")

# --------------------------------------------------------------------------
if bus_lane_feasible:
    print("=== 'Evvel/Sonra' overlay ile video gosterilir ===\n")

    bus_lane_width_px_warped = BUS_LANE_REQUIRED_M * px_per_meter

    lane_warped_pts = np.array([
        [WARPED_SIZE_PX - bus_lane_width_px_warped, WARPED_SIZE_PX],
        [WARPED_SIZE_PX, WARPED_SIZE_PX],
        [WARPED_SIZE_PX, 0],
        [WARPED_SIZE_PX - bus_lane_width_px_warped, 0],
    ], dtype=np.float32).reshape(-1, 1, 2)

    lane_original_pts = cv2.perspectiveTransform(lane_warped_pts, M_inv)
    lane_original_pts = lane_original_pts.reshape(-1, 2).astype(np.int32)

    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        results = model(frame, conf=0.5, verbose=False)
        annotated_frame = results[0].plot(labels=False, conf=False)

        overlay = annotated_frame.copy()
        cv2.fillPoly(overlay, [lane_original_pts], (0, 200, 255))
        cv2.addWeighted(overlay, 0.35, annotated_frame, 0.65, 0, annotated_frame)
        cv2.polylines(annotated_frame, [lane_original_pts], True, (0, 200, 255), 2)

        cv2.putText(annotated_frame, "TOVSIYYE OLUNAN AVTOBUS ZOLAGI",
                    (40, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 200, 255), 2)
        cv2.putText(annotated_frame, f"Ortalama bosluq: {avg_leftover:.2f}m",
                    (40, 75), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2)

        cv2.imshow("Baku Transit Optimizer - Evvel-Sonra Overlay", annotated_frame)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()
else:
    print("Tovsiyye musbet olmadigi ucun overlay gosterilmir.")
    cap.release()