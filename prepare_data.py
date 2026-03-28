import os
import cv2
import numpy as np

from utils import get_face_landmarks

data_dir = './data'

output = []
# 1. Берем отсортированный список папок
emotion_folders = sorted(os.listdir(data_dir))

for emotion_indx, emotion_name in enumerate(emotion_folders):
    folder_path = os.path.join(data_dir, emotion_name)
    print(f"Обработка папки: {emotion_name} (индекс {emotion_indx})")

    for image_name in os.listdir(folder_path):
        image_path = os.path.join(folder_path, image_name)
        image = cv2.imread(image_path)

        if image is None:
            continue

        face_landmarks = get_face_landmarks(image)

        if len(face_landmarks) > 0:
            # Создаем новую копию списка, добавляем индекс и сохраняем
            row = face_landmarks + [float(emotion_indx)]
            output.append(row)

if output:
    np.savetxt('data.txt', np.asarray(output), fmt='%.6f')
    print("Сохранили data.txt с", len(output), "записями")
else:
    print("Нет данных для сохранения!")