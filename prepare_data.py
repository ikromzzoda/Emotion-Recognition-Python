import os
import cv2
import numpy as np
from multiprocessing import Pool, cpu_count

from utils import get_face_landmarks

data_dir = './data'

def process_image(args):
    """Обрабатывает одно изображение — возвращает landmarks + метку или None."""
    image_path, emotion_indx = args
    image = cv2.imread(image_path)
    if image is None:
        return None
    face_landmarks = get_face_landmarks(image)
    if len(face_landmarks) > 0:
        return face_landmarks + [float(emotion_indx)]
    return None

if __name__ == '__main__':
    emotion_folders = sorted(os.listdir(data_dir))

    # Собираем список всех задач (путь к файлу + индекс эмоции)
    tasks = []
    for emotion_indx, emotion_name in enumerate(emotion_folders):
        folder_path = os.path.join(data_dir, emotion_name)
        print(f"Подготовка папки: {emotion_name} (индекс {emotion_indx})")
        for image_name in os.listdir(folder_path):
            image_path = os.path.join(folder_path, image_name)
            tasks.append((image_path, emotion_indx))

    print(f"\nВсего изображений: {len(tasks)}")
    print(f"Используем {cpu_count()} ядер (из 8)...\n")

    # Параллельная обработка на всех 8 ядрах
    with Pool(processes=8) as pool:
        results = pool.map(process_image, tasks)

    # Фильтруем None (изображения без лица)
    output = [r for r in results if r is not None]

    if output:
        np.savetxt('data.txt', np.asarray(output), fmt='%.6f')
        print(f"Сохранили data.txt с {len(output)} записями")
        print(f"Пропущено (нет лица): {len(tasks) - len(output)} изображений")
    else:
        print("Нет данных для сохранения!")