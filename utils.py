import cv2
import math
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

base_options = python.BaseOptions(model_asset_path="face_landmarker.task")
options = vision.FaceLandmarkerOptions(base_options=base_options, num_faces=1)
detector = vision.FaceLandmarker.create_from_options(options)

def _dist(a, b):
    return math.sqrt((a.x - b.x)**2 + (a.y - b.y)**2 + (a.z - b.z)**2)

def get_face_landmarks(image):
    image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=image_rgb)
    results = detector.detect(mp_image)

    if not results.face_landmarks:
        return []

    lms = results.face_landmarks[0]

    # Нормализация: опорная точка — кончик носа (4)
    nose      = lms[4]
    face_width = abs(lms[234].x - lms[454].x) + 1e-6

    # 1. Нормализованные координаты всех точек
    coords = []
    for lm in lms:
        coords.extend([
            (lm.x - nose.x) / face_width,
            (lm.y - nose.y) / face_width,
            (lm.z - nose.z) / face_width,
        ])

    # 2. Ключевые расстояния (делим на face_width для инвариантности к дистанции)

    # --- Рот ---
    mouth_width   = _dist(lms[61],  lms[291])  / face_width   # ширина рта
    mouth_height  = _dist(lms[13],  lms[14])   / face_width   # высота рта (открытость)
    lip_corner_L  = (lms[61].y  - nose.y)      / face_width   # уголок рта лево (вверх/вниз)
    lip_corner_R  = (lms[291].y - nose.y)      / face_width   # уголок рта право
    upper_lip_raise = (nose.y - lms[0].y)      / face_width   # подъём верхней губы

    # --- Глаза ---
    eye_open_L    = _dist(lms[159], lms[145])  / face_width   # раскрытость левого глаза
    eye_open_R    = _dist(lms[386], lms[374])  / face_width   # раскрытость правого глаза
    eye_width_L   = _dist(lms[33],  lms[133])  / face_width   # ширина левого глаза
    eye_width_R   = _dist(lms[362], lms[263])  / face_width   # ширина правого глаза

    # --- Брови ---
    brow_height_L = (nose.y - lms[105].y)      / face_width   # высота левой брови
    brow_height_R = (nose.y - lms[334].y)      / face_width   # высота правой брови
    brow_inner_dist = _dist(lms[55], lms[285]) / face_width   # расстояние между бровями (нахмуренность)
    brow_raise_L  = _dist(lms[33],  lms[105])  / face_width   # подъём внешнего угла брови лево
    brow_raise_R  = _dist(lms[263], lms[334])  / face_width   # подъём внешнего угла брови право

    # --- Нос и щёки ---
    nose_wrinkle  = _dist(lms[168], lms[6])    / face_width   # морщина носа (отвращение)
    cheek_raise_L = (nose.y - lms[116].y)      / face_width   # подъём щеки лево (улыбка)
    cheek_raise_R = (nose.y - lms[345].y)      / face_width   # подъём щеки право

    # --- Подбородок и нижняя часть ---
    jaw_drop      = _dist(lms[152], nose)       / face_width   # опускание челюсти (удивление)
    chin_height   = (lms[152].y - nose.y)       / face_width   # позиция подбородка

    distances = [
        mouth_width, mouth_height, lip_corner_L, lip_corner_R, upper_lip_raise,
        eye_open_L, eye_open_R, eye_width_L, eye_width_R,
        brow_height_L, brow_height_R, brow_inner_dist, brow_raise_L, brow_raise_R,
        nose_wrinkle, cheek_raise_L, cheek_raise_R,
        jaw_drop, chin_height,
    ]

    return coords + distances