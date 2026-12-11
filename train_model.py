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
    df = pd.read_csv(data_file)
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
