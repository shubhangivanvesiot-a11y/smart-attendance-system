
import cv2
import os
import numpy as np

def get_images_and_labels(path):
    image_paths = [os.path.join(path, f) for f in os.listdir(path)]
    face_samples = []
    ids = []
    for imagePath in image_paths:
        if not imagePath.lower().endswith(('.png','.jpg','.jpeg')):
            continue
        gray_img = cv2.imread(imagePath, cv2.IMREAD_GRAYSCALE)
        id_ = int(os.path.split(imagePath)[-1].split(".")[1])
        face_samples.append(gray_img)
        ids.append(id_)
    return face_samples, ids

def train_model():
    recognizer = cv2.face.LBPHFaceRecognizer_create()
    faces, ids = get_images_and_labels('dataset')
    if len(faces) == 0:
        print("No images found in dataset. Capture first.")
        return
    recognizer.train(faces, np.array(ids))
    os.makedirs('trainer', exist_ok=True)
    recognizer.save('trainer/trainer.yml')
    print("Model trained and saved to trainer/trainer.yml")
