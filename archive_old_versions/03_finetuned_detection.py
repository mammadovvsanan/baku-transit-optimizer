import cv2
from ultralytics import YOLO

print("Fine-tuned model yuklenir...")
model = YOLO("best.pt")  # artiq oz oyretdiyin model
print("Model yuklendi!")
print("Model taniyacagi siniflar:", model.names)

video_path = 'test_video3.mp4'
cap = cv2.VideoCapture(video_path)
print("Video aciqdir:", cap.isOpened())

while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        print("Video bitdi!")
        break

    results = model(frame, conf=0.5)
    annotated_frame = results[0].plot()

    cv2.imshow("Fine-tuned Model Test", annotated_frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()