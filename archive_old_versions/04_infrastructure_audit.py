"""
Faza 5 (duzeldilmis): Infrastruktur Auditi - ZAMAN UZRE ORTALAMAYA ESASLANIR

Onemli fərq əvvəlki versiyadan:
- Evvelki versiya: her tek kadrda ani doluluğa gore "tovsiyye" verirdi
  (bu, "az masin var = bos, cox masin var = dolu" kimi yanlis
  bir mentiqe aparirdi - halbuki bu, sadece o anki traffiqi gosterir,
  yolun STRUKTURCA lazimsiz genis olub-olmadigini gostermir)
- Bu versiya: butun video boyu (yuzlerle kadr) doluluq faizini
  yigib, YALNIZ VIDEO BITENDE, ORTALAMAYA esaslanaraq bir defe
  qerar verir. Bu, "bu yol adeten nece istifade olunur" sualina
  cavab verir, "bu anda nece gorunur" sualina yox.
"""

import cv2
import numpy as np
from ultralytics import YOLO

print("Fine-tuned model yuklenir...")
model = YOLO("best.pt")
print("Model yuklendi! Siniflar:", model.names)

video_path = 'test_video4.mp4'  # uygun perspektivli (yuxaridan) video
cap = cv2.VideoCapture(video_path)

ret, first_frame = cap.read()
if not ret:
    print("Video acilmadi!")
    exit()

frame_height, frame_width = first_frame.shape[:2]
cap.set(cv2.CAP_PROP_POS_FRAMES, 0)

one_third_y = int(frame_height * 0.50)
road_zone_pts = np.array([
    [0, one_third_y],
    [frame_width, one_third_y],
    [frame_width, frame_height],
    [0, frame_height]
], np.int32).reshape((-1, 1, 2))

total_road_width = frame_width

# --- BUTUN VIDEO BOYU DOLULUQ TARIXCESINI YIGIRIQ ---
occupancy_history = []
frame_count = 0

while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        print("Video bitdi!")
        break

    frame_count += 1
    results = model(frame, conf=0.5)
    annotated_frame = results[0].plot()

    occupied_intervals = []
    for box in results[0].boxes:
        x1, y1, x2, y2 = map(int, box.xyxy[0])
        x1, x2 = max(0, x1), min(frame_width, x2)
        cx, cy = int((x1 + x2) / 2), int((y1 + y2) / 2)

        is_inside = cv2.pointPolygonTest(road_zone_pts, (cx, cy), False)
        if is_inside >= 0:
            occupied_intervals.append((x1, x2))

    occupied_width = 0
    if occupied_intervals:
        occupied_intervals.sort()
        merged = [occupied_intervals[0]]
        for cur in occupied_intervals[1:]:
            last = merged[-1]
            if cur[0] <= last[1]:
                merged[-1] = (last[0], max(last[1], cur[1]))
            else:
                merged.append(cur)
        occupied_width = sum(e - s for s, e in merged)

    occupancy_percent = (occupied_width / total_road_width) * 100
    occupancy_history.append(occupancy_percent)  # <-- YADDASA YIGIRIQ, hele qerar vermirik

    # Ekranda YALNIZ "canli izleme" gosteririk, "tovsiyye" YOX
    # (tovsiyye yalniz video bitende, ortalamaya esasen verilecek)
    running_avg = sum(occupancy_history) / len(occupancy_history)
    cv2.putText(annotated_frame, f"Ani doluluq: {occupancy_percent:.0f}%  |  Kadr: {frame_count}",
                (40, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2)
    cv2.putText(annotated_frame, f"Ortalama doluluq (indiyedek): {running_avg:.1f}%",
                (40, 80), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
    cv2.putText(annotated_frame, "(Yekun tovsiyye YALNIZ video bitende verilecek)",
                (40, 120), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 200), 1)

    cv2.line(annotated_frame, (0, one_third_y), (frame_width, one_third_y), (0, 0, 255), 2)
    cv2.imshow("Baku Transit Optimizer - Fine-tuned Model", annotated_frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()

# --------------------------------------------------------------------------
# YEKUN QERAR - BUTUN VIDEO BOYU ORTALAMAYA ESASEN (bir defe, video bitende)
# --------------------------------------------------------------------------
if occupancy_history:
    final_avg_occupancy = sum(occupancy_history) / len(occupancy_history)
    final_avg_dead = 100 - final_avg_occupancy
    max_occupancy = max(occupancy_history)  # pik saat / en dolu an
    min_occupancy = min(occupancy_history)  # en bos an

    print("\n" + "=" * 60)
    print("YEKUN INFRASTRUKTUR AUDITI (butun video boyu, "
          f"{len(occupancy_history)} kadr esasinda)")
    print("=" * 60)
    print(f"Ortalama doluluq:     {final_avg_occupancy:.1f}%")
    print(f"Ortalama bos asfalt:  {final_avg_dead:.1f}%")
    print(f"Ən dolu an (pik):     {max_occupancy:.1f}%")
    print(f"Ən bos an:            {min_occupancy:.1f}%")
    print("-" * 60)

    # QERAR MENTIQI: pik saatda belə strukturca bos qalan yer varmi?
    # Bunun ucun "en dolu an"i (pik traffiqi) nezere aliriq -
    # eger PIK saatda belə ortalama 25%+ bos qalirsa, bu, hec vaxt
    # tam istifade olunmayan, strukturca artiq bir sahedir.
    if max_occupancy < 75:
        print("TOVSIYYE: Bu yol, EN YUKSEK traffiq anında belə "
              f"tam doldurulmur (pik doluluq yalniz {max_occupancy:.0f}%).")
        print("Bu, STRUKTURCA lazimsiz genis bir sahe oldugunu gosterir -")
        print("avtobus zolagi ELAVE ETMEK ucun uygun namizeddir.")
    elif final_avg_occupancy > 70:
        print("TOVSIYYE: Bu yol daim yuksek doluluqla isleyir "
              f"(ortalama {final_avg_occupancy:.0f}%).")
        print("Zolaq DARALTMAQ RISKLIDIR - movcud tutum artiq real "
              "telebata uygundur.")
    else:
        print("TOVSIYYE: Qarisiq nesice - bu yol bezi anlarda dolu, "
              "bezi anlarda bosdur.")
        print("Elave, daha uzun muddetli (bir nece saat/gun) musahide "
              "tovsiye olunur.")
    print("=" * 60)
else:
    print("Hec bir kadr analiz olunmadi.")