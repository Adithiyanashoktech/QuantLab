
import pandas as pd
import numpy as np

from sklearn.ensemble import (
    RandomForestClassifier,
    GradientBoostingClassifier
)

from sklearn.metrics import (
    accuracy_score,
    precision_score
)

from config import FEATURES, TRAINING_RATIO


def _create_models():

    return {

        "Random Forest": RandomForestClassifier(
            n_estimators=200,
            max_depth=6,
            min_samples_leaf=5,
            class_weight="balanced",
            random_state=42,
            n_jobs=-1
        ),

        "Gradient Boosting": GradientBoostingClassifier(
            n_estimators=100,
            learning_rate=0.05,
            max_depth=2,
            random_state=42
        )

    }


def train_models(data):

    if len(data) < 300:
        return None

    split = int(len(data) * TRAINING_RATIO)

    train = data.iloc[:split].copy()
    test = data.iloc[split:].copy()

    if train["Target"].nunique() < 2:
        return None

    X_train = train[FEATURES]
    y_train = train["Target"]

    X_test = test[FEATURES]
    y_test = test["Target"]

    models = _create_models()

    trained_models = {}

    predictions = []

    for name, model in models.items():

        model.fit(X_train, y_train)

        predicted = model.predict(X_test)

        probability = model.predict_proba(
            X_test
        )[:, 1]

        accuracy = accuracy_score(
            y_test,
            predicted
        )

        precision = precision_score(
            y_test,
            predicted,
            zero_division=0
        )

        trained_models[name] = model

        predictions.append({

            "Model": name,

            "Accuracy": accuracy,

            "Precision": precision,

            "Probabilities": probability

        })

    return {
        "models": trained_models,
        "train": train,
        "test": test,
        "predictions": predictions
    }


def predict_latest_probability(data):

    training = data.dropna(
        subset=FEATURES + ["Target"]
    )

    latest = data.dropna(
        subset=FEATURES
    ).tail(1)

    if len(training) < 300 or latest.empty:
        return None

    if training["Target"].nunique() < 2:
        return None

    probabilities = []

    for model in _create_models().values():

        model.fit(
            training[FEATURES],
            training["Target"]
        )

        probabilities.append(
            model.predict_proba(
                latest[FEATURES]
            )[0, 1]
        )

    return float(np.mean(probabilities))


def ensemble_predictions(model_results):

    if model_results is None:
        return None

    probabilities = []

    for model in model_results["predictions"]:

        probabilities.append(
            model["Probabilities"]
        )

    # Average the independent model probabilities.
    combined = np.mean(
        probabilities,
        axis=0
    )

    output = model_results["test"].copy()

    output["Probability"] = combined

    output["Predicted"] = (
        combined >= 0.50
    ).astype(int)

    return output
