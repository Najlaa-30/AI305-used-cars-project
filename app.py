
from flask import Flask, request, jsonify
import pandas as pd
import joblib
from pathlib import Path

app = Flask(__name__)

BASE_DIR = Path(__file__).resolve().parent

regression_model = joblib.load(
    BASE_DIR / "models" / "regression_model.joblib"
)

classification_model = joblib.load(
    BASE_DIR / "models" / "classification_model.joblib"
)

def prepare_input(model, data):
    features = model.feature_names_in_.tolist()

    if not isinstance(data, dict):
        raise ValueError("Input must be a JSON object.")

    missing = [f for f in features if f not in data]

    if missing:
        raise ValueError(
            "Missing features: " + ", ".join(missing)
        )

    return pd.DataFrame(
        [data], columns=features
    )

@app.route("/predict_price", methods=["POST"])
def predict_price():
    try:
        data = request.get_json()
        X = prepare_input(regression_model, data)
        prediction = regression_model.predict(X)[0]

        return jsonify({
            "predicted_price": round(float(prediction), 2),
            "currency": "SAR"
        })

    except Exception as e:
        return jsonify({"error": str(e)}), 400

@app.route("/predict_gear", methods=["POST"])
def predict_gear():
    try:
        data = request.get_json()
        X = prepare_input(classification_model, data)
        prediction = classification_model.predict(X)[0]

        return jsonify({
            "predicted_gear_type": str(prediction)
        })

    except Exception as e:
        return jsonify({"error": str(e)}), 400

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000)
