from flask import Flask, request, jsonify
import pickle
import pandas as pd

app = Flask(__name__)

# Load saved artifacts
with open("football_logistic_model.pkl", "rb") as f:
    model = pickle.load(f)

with open("football_scaler.pkl", "rb") as f:
    scaler = pickle.load(f)

with open("football_features.pkl", "rb") as f:
    feature_names = pickle.load(f)


@app.route("/")
def home():
    return jsonify({
        "message": "Football match prediction API is running."
    })


@app.route("/predict", methods=["POST"])
def predict():
    data = request.get_json()

    # Convert input JSON to DataFrame
    input_df = pd.DataFrame([data])

    # Ensure all expected columns exist
    for col in feature_names:
        if col not in input_df.columns:
            input_df[col] = 0

    # Keep columns in the exact training order
    input_df = input_df[feature_names]

    # Scale input
    input_scaled = scaler.transform(input_df)

    # Predict
    prediction = model.predict(input_scaled)[0]
    probability = model.predict_proba(input_scaled)[0][1]

    result = "Win" if prediction == 1 else "Not Win"

    return jsonify({
        "prediction": result,
        "win_probability": round(float(probability), 4)
    })


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000)