import os
import cv2
import numpy as np

from utils import get_face_landmarks

data_dir = './data'

output = []
for emotion_indx, emotion in enumerate(sorted(os.listdir(data_dir))):
    for emotion in os.listdir(data_dir):
        for image_path_ in os.listdir(os.path.join(data_dir, emotion)):
            image_path = os.path.join(data_dir, emotion, image_path_)

            image = cv2.imread(image_path)

            face_landmarks = get_face_landmarks(image)

            if len(face_landmarks) > 0:
                face_landmarks.append(emotion_indx)
                output.append(face_landmarks)

if output:
    np.savetxt('data.txt', np.asarray(output), fmt='%.6f')
    print("Сохранили data.txt с", len(output), "записями")
else:
    print("Нет данных для сохранения!")