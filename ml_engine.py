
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

    models = {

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
