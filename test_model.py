import cv2
import pickle
from collections import deque, Counter

from utils import get_face_landmarks

# Загружаем модель
with open('./model', 'rb') as f:
    model = pickle.load(f)

# Список эмоций (индексы должны совпадать с метками в data.txt)
emotions = ['Angry', 'Happy', 'Neutral', 'Sad', 'Surprised']

# Буфер для сглаживания предсказаний (последние 10 кадров)
prediction_buffer = deque(maxlen=10)

cap = cv2.VideoCapture(0)

# Настройка камеры 720p 16:9 30fps
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
cap.set(cv2.CAP_PROP_FPS, 30)
cap.set(cv2.CAP_PROP_AUTO_EXPOSURE, 1)

while True:
    ret, frame = cap.read()
    if not ret:
        break

    # Получаем точки лица
    face_landmarks = get_face_landmarks(frame)

    if face_landmarks and len(face_landmarks) > 0:
        # Предсказываем эмоцию текущего кадра
        pred = int(model.predict([face_landmarks])[0])
        prediction_buffer.append(pred)

        # Берём наиболее частую эмоцию из буфера (сглаживание)
        stable_pred = Counter(prediction_buffer).most_common(1)[0][0]
        emotion_label = emotions[stable_pred]

        # Считаем уверенность как долю голосов в буфере
        confidence = Counter(prediction_buffer)[stable_pred] / len(prediction_buffer)

        # Отображаем эмоцию и уверенность
        cv2.putText(frame,
                    f"{emotion_label} ({confidence * 100:.0f}%)",
                    (50, 70),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    1.5,
                    (0, 255, 0),
                    3)
    else:
        # Лицо не найдено — сбрасываем буфер
        prediction_buffer.clear()
        cv2.putText(frame, "No Face Detected", (50, 70),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)

    cv2.imshow('Emotion Recognition', frame)

    # Выход по нажатию клавиши 'q'
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
