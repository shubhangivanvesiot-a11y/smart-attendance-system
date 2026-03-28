
import cv2
import csv
import datetime
import os

def mark_attendance(uid):
    file = "attendance.csv"
    exists = os.path.isfile(file)
    with open(file, "a", newline="") as f:
        writer = csv.writer(f)
        if not exists:
            writer.writerow(["ID","Date","Time"])
        now = datetime.datetime.now()
        writer.writerow([uid, now.strftime("%Y-%m-%d"), now.strftime("%H:%M:%S")])

def recognize_and_mark():
    recognizer = cv2.face.LBPHFaceRecognizer_create()
    if not os.path.exists('trainer/trainer.yml'):
        print("Train model first.")
        return
    recognizer.read('trainer/trainer.yml')
    face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')

    cam = cv2.VideoCapture(0)
    print("Recognizing... Press 'q' to quit.")
    marked_ids = set()

    while True:
        ret, img = cam.read()
        if not ret:
            break
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        faces = face_cascade.detectMultiScale(gray, 1.2, 5)

        for (x,y,w,h) in faces:
            id_, conf = recognizer.predict(gray[y:y+h, x:x+w])
            if conf < 70:
                label = f"ID {id_}"
                if id_ not in marked_ids:
                    mark_attendance(id_)
                    marked_ids.add(id_)
            else:
                label = "Unknown"

            cv2.rectangle(img,(x,y),(x+w,y+h),(0,255,0),2)
            cv2.putText(img, label, (x,y-10), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255,255,255), 2)

        cv2.imshow('Recognize', img)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cam.release()
    cv2.destroyAllWindows()
