from flask import Flask, request, jsonify
import joblib
import pandas as pd
app = Flask(__name__)
reg_model = joblib.load("models/regression_model.joblib")
clf_model = joblib.load("models/classification_model.joblib")
REG_FEATURES = list(reg_model.feature_names_in_)
CLF_FEATURES = list(clf_model.feature_names_in_)

def to_df(data, features):
   missing = [f for f in features if f not in data]
   if missing:
       return None, missing
   return pd.DataFrame([{f: data[f] for f in features}]), []

@app.route("/predict_price", methods=["POST"])
def predict_price():
   df, missing = to_df(request.get_json(), REG_FEATURES)
   if df is None:
       return jsonify({"error": "missing features", "missing": missing}), 400
   pred = reg_model.predict(df)[0]
   return jsonify({"predicted_price": round(float(pred), 2)})

@app.route("/predict_gear", methods=["POST"])
def predict_gear():
   df, missing = to_df(request.get_json(), CLF_FEATURES)
   if df is None:
       return jsonify({"error": "missing features", "missing": missing}), 400
   pred = clf_model.predict(df)[0]
   return jsonify({"predicted_gear_type": str(pred)})

if __name__ == "__main__":
   app.run(host="0.0.0.0", port=5000)
