import pickle

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, confusion_matrix

# Load data from txt file
# Assumes values are separated by spaces or tabs; adjust delimiter if needed
data = np.loadtxt('data.txt')

# Split features and labels
X = data[:, :-1]  # all columns except last
y = data[:, -1]   # last column as label

# Split into train and test sets (60% train, 40% test)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y, shuffle=True)

# Пример с более точными настройками
clf = RandomForestClassifier(
    n_estimators=200,      # Увеличили количество деревьев
    max_depth=10,          # Ограничили глубину, чтобы не переучить
    min_samples_split=5,   # Узел делится, если в нем хотя бы 5 объектов
    random_state=42        # Для воспроизводимости результата
)

# Train the model
clf.fit(X_train, y_train)

# Make predictions on test set
y_pred = clf.predict(X_test)

# Evaluate
print("Accuracy:", accuracy_score(y_test, y_pred) * 100, "%")
print(confusion_matrix(y_test, y_pred))

with open('./model', 'wb') as f:
    pickle.dump(clf, f)