import cv2
import numpy as np
import pandas as pd
import os
from datetime import datetime
from tensorflow.keras.models import load_model

os.makedirs("outputs", exist_ok=True)

# Load model
model = load_model("models/emotion_model.h5")

emotions = ['angry', 'disgust', 'fear', 'happy', 'neutral', 'sad', 'surprise']
engaged_classes = ['happy', 'neutral', 'surprise']

face_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
)

cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)

while True:
    ret, frame = cap.read()
    if not ret:
        break

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(gray, 1.3, 5)

    total = 0
    engaged = 0

    for (x, y, w, h) in faces:
        total += 1

        face = gray[y:y+h, x:x+w]
        face = cv2.resize(face, (48,48))
        face = face / 255.0
        face = np.reshape(face, (1,48,48,1))

        prediction = model.predict(face, verbose=0)
        emotion = emotions[np.argmax(prediction)]

        if emotion in engaged_classes:
            engaged += 1

        cv2.rectangle(frame, (x,y), (x+w,y+h), (255,0,0), 2)
        cv2.putText(frame, emotion, (x, y-10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0,255,0), 2)

    not_engaged = total - engaged
    percent = int((engaged/total)*100) if total > 0 else 0

    # Save to CSV
    row = {
        "time": datetime.now().strftime("%H:%M:%S"),
        "total": total,
        "engaged": engaged,
        "not_engaged": not_engaged,
        "engagement_percent": percent
    }

    pd.DataFrame([row]).to_csv(
        "outputs/engagement_log.csv",
        mode="a",
        header=False,
        index=False
    )

    # Show stats on webcam
    cv2.putText(frame, f"Engagement: {percent}%", (10,30),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (0,255,255), 2)

    cv2.imshow("Smart Classroom Analyzer", frame)

    if cv2.waitKey(3000) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()