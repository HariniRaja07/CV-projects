import cv2
import time
import winsound
import csv
from datetime import datetime
import os

# Load cascades
face_cascade = cv2.CascadeClassifier("haarcascade_frontalface_default.xml")
eye_cascade = cv2.CascadeClassifier("haarcascade_eye.xml")

cap = cv2.VideoCapture(0)

eyes_closed_start = None
ALERT_TIME = 5  # seconds
alert_played = False

LOG_FILE = "sleep_log.csv"

# Create CSV file if not exists
if not os.path.exists(LOG_FILE):
    with open(LOG_FILE, mode="w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["Date", "Time", "Status"])

while True:
    ret, frame = cap.read()
    if not ret:
        break

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(gray, 1.3, 5)

    for (x, y, w, h) in faces:
        cv2.rectangle(frame, (x, y), (x+w, y+h), (0, 255, 0), 2)

        roi_gray = gray[y:y+h, x:x+w]
        roi_color = frame[y:y+h, x:x+w]

        eyes = eye_cascade.detectMultiScale(roi_gray, 1.3, 5)

        if len(eyes) == 0:
            if eyes_closed_start is None:
                eyes_closed_start = time.time()
            else:
                elapsed = time.time() - eyes_closed_start
                if elapsed >= ALERT_TIME:
                    cv2.putText(
                        frame,
                        "ALERT: EMPLOYEE SLEEPING!",
                        (50, 50),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        1,
                        (0, 0, 255),
                        3
                    )

                    if not alert_played:
                        winsound.Beep(1000, 1000)

                        now = datetime.now()
                        date = now.strftime("%Y-%m-%d")
                        current_time = now.strftime("%H:%M:%S")

                        with open(LOG_FILE, mode="a", newline="") as file:
                            writer = csv.writer(file)
                            writer.writerow([date, current_time, "Employee Sleeping"])

                        alert_played = True
        else:
            eyes_closed_start = None
            alert_played = False

        for (ex, ey, ew, eh) in eyes:
            cv2.rectangle(roi_color, (ex, ey), (ex+ew, ey+eh), (255, 0, 0), 2)

    cv2.imshow("Employee Alertness Monitoring", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
