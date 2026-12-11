"""Обучает классификатор букв на data/landmarks.csv и сохраняет models/asl_model.joblib."""

import os

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import train_test_split

DATA_FILE = os.path.join("data", "landmarks.csv")
MODEL_FILE = os.path.join("models", "asl_model.joblib")


def train(data_file=DATA_FILE, model_file=MODEL_FILE):
    if not os.path.exists(data_file):
        raise SystemExit("Нет файла data/landmarks.csv. Сначала запусти collect_data.py")
    df = pd.read_csv(data_file)
    counts = df["label"].value_counts()
    if len(df) == 0:
        raise SystemExit("В data/landmarks.csv нет примеров. Запусти collect_data.py, "
                         "нажми ПРОБЕЛ на каждой букве и дождись счётчика 150/150")
    if len(counts) < 2:
        raise SystemExit(f"Записана только буква {counts.index[0]}. Нужно минимум две разные буквы")
    if counts.min() < 5:
        raise SystemExit(f"Слишком мало примеров:\n{counts.to_string()}\nНужно хотя бы по 5 на букву, лучше 150")
    X = df.drop(columns=["label"]).values.astype(np.float32)
    y = df["label"].values
    print(f"Примеров: {len(df)}, букв: {df['label'].nunique()}")

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    model = RandomForestClassifier(n_estimators=300, random_state=42, n_jobs=-1)
    model.fit(X_train, y_train)

    pred = model.predict(X_test)
    acc = accuracy_score(y_test, pred)
    print(f"Точность на тесте: {acc:.1%}")
    print(classification_report(y_test, pred, zero_division=0))

    os.makedirs(os.path.dirname(model_file), exist_ok=True)
    joblib.dump(model, model_file)
    print("Модель сохранена:", model_file)
    return acc


if __name__ == "__main__":
    train()
