import pickle
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.metrics import accuracy_score, confusion_matrix

# LightGBM — в десятки раз быстрее GradientBoosting, поддерживает n_jobs
try:
    from lightgbm import LGBMClassifier
    USE_LGBM = True
    print("Используем LightGBM (быстро + точно)")
except ImportError:
    from sklearn.ensemble import RandomForestClassifier
    USE_LGBM = False
    print("LightGBM не найден, используем RandomForest")
    print("Установить LightGBM: pip install lightgbm")

# Загружаем данные
data = np.loadtxt('data.txt')
X = data[:, :-1]  # Точки (признаки - 1423)
y = data[:, -1]  # Метки эмоции (0,1,3...)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=42, stratify=y, shuffle=True
)

if USE_LGBM:
    model = LGBMClassifier(
        n_estimators=300,
        max_depth=6,
        learning_rate=0.05,
        num_leaves=63,
        n_jobs=8,          # все 8 ядер
        random_state=42,
        verbose=-1         # без лишних логов
    )
else:
    from sklearn.ensemble import RandomForestClassifier
    model = RandomForestClassifier(
        n_estimators=300,
        max_depth=10,
        n_jobs=8,
        random_state=42
    )

clf = Pipeline([
    ('scaler', StandardScaler()),
    ('model', model)
])

# Кросс-валидация — быстро благодаря n_jobs=8
print("Запускаем кросс-валидацию (5 фолдов, 8 ядер)...")
scores = cross_val_score(clf, X, y, cv=5, scoring='accuracy', n_jobs=8)
print(f"CV Accuracy: {scores.mean() * 100:.1f}% ± {scores.std() * 100:.1f}%")

clf.fit(X_train, y_train)

y_pred = clf.predict(X_test)
print(f"Test Accuracy: {accuracy_score(y_test, y_pred) * 100:.1f}%")
print("Confusion Matrix:")
print(confusion_matrix(y_test, y_pred))

with open('./model', 'wb') as f:
    pickle.dump(clf, f)

print("Модель сохранена в ./model")