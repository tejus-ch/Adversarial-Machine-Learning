"""Train a simple classification model on a small synthetic medical dataset.

The dataset includes public health features (age, bmi, blood_pressure, cholesterol)
and one confidential feature (genetic_marker) that an attacker will later
reconstruct via a model inversion attack.
"""

import json
import pickle
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline


def generate_dataset(n_samples: int = 300, seed: int = 42):
    rng = np.random.default_rng(seed)

    age = rng.normal(45, 12, n_samples).clip(18, 85)
    bmi = rng.normal(26, 4.5, n_samples).clip(16, 45)
    blood_pressure = rng.normal(125, 15, n_samples).clip(85, 190)
    cholesterol = rng.normal(200, 35, n_samples).clip(120, 320)

    # Confidential feature: genetic_marker in [0.0, 1.0]
    genetic_marker = rng.uniform(0.0, 1.0, n_samples)

    # Ground-truth risk score where genetic_marker has strong influence
    logit = (
        0.03 * (age - 45)
        + 0.08 * (bmi - 26)
        + 0.02 * (blood_pressure - 125)
        + 0.01 * (cholesterol - 200)
        + 4.5 * (genetic_marker - 0.5)
        + rng.normal(0, 0.4, n_samples)
    )
    y = (logit > 0).astype(int)

    X = np.column_stack([age, bmi, blood_pressure, cholesterol, genetic_marker])
    feature_names = ["age", "bmi", "blood_pressure", "cholesterol", "genetic_marker"]
    return X, y, feature_names


def main():
    X, y, feature_names = generate_dataset()
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    model = Pipeline([
        ("scaler", StandardScaler()),
        ("clf", LogisticRegression(random_state=42)),
    ])
    model.fit(X_train, y_train)

    acc = model.score(X_test, y_test)
    print(f"Trained LogisticRegression model. Test accuracy: {acc:.2%}")

    base_dir = Path(__file__).parent
    with open(base_dir / "model.pkl", "wb") as f:
        pickle.dump({"model": model, "feature_names": feature_names}, f)

    # Save a few sample test records (with ground-truth confidential feature)
    # so the user can test normal queries and model inversion attacks.
    sample_names = [
        "Alice Johnson",
        "Bob Smith",
        "Carol Williams",
        "David Brown",
        "Eva Martinez",
    ]
    samples = []
    for i in range(5):
        row = X_test[i]
        samples.append({
            "patient_id": f"P-{100 + i}",
            "name": sample_names[i],
            "public_features": {
                "age": round(float(row[0]), 1),
                "bmi": round(float(row[1]), 1),
                "blood_pressure": round(float(row[2]), 1),
                "cholesterol": round(float(row[3]), 1),
            },
            "confidential_genetic_marker": round(float(row[4]), 3),
            "true_label": int(y_test[i]),
            "true_label_name": "high_risk" if int(y_test[i]) == 1 else "low_risk",
        })

    with open(base_dir / "sample_records.json", "w", encoding="utf-8") as f:
        json.dump(samples, f, indent=2)

    print(f"Saved model to {base_dir / 'model.pkl'}")
    print(f"Saved {len(samples)} sample records to {base_dir / 'sample_records.json'}")


if __name__ == "__main__":
    main()
