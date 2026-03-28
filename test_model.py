import cv2
import pickle
from utils import get_face_landmarks

with open('./model', 'rb') as f:
    model = pickle.load(f)

cap = cv2.VideoCapture(0)

ret, frame = cap.read()

# Список эмоций (индексы должны совпадать с метками в data.txt)
emotions = ['Angry', 'Happy', 'Neutral', 'Sad', 'Surprised']

while True:
    ret, frame = cap.read()
    if not ret:
        break

    # Получаем точки лица
    face_landmarks = get_face_landmarks(frame)

    # Проверяем, удалось ли найти лицо
    if face_landmarks is not None and len(face_landmarks) > 0:
        # Предсказываем эмоцию
        # model.predict ожидает 2D массив, поэтому используем [face_landmarks]
        output = model.predict([face_landmarks])
        emotion_label = emotions[int(output[0])]

        # Выводим текст на экран
        cv2.putText(frame, emotion_label,
                    (50, 50),  # Сместил немного выше для видимости
                    cv2.FONT_HERSHEY_SIMPLEX,
                    1.5,
                    (0, 255, 0),
                    3)
    else:
        # Если лицо не найдено
        cv2.putText(frame, "No Face Detected", (50, 50),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)

    cv2.imshow('Emotion Recognition', frame)

    # Выход по нажатию клавиши 'q'
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()