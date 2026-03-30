
from flask import Flask, request, jsonify
import numpy as np
import pickle

model = pickle.load(open("rf_model.pkl", "rb"))

app = Flask(__name__)

@app.route("/")
def home():
    return "SoC Prediction API is running!"

@app.route("/predict", methods=["POST"])
def predict():
    try:
        data = request.get_json()

        features = [
            data["Voltage_measured"],
            data["Current_measured"],
            data["Temperature_measured"],
            data["Time"],
            data["Current_charge"]
        ]

        features = np.array(features).reshape(1, -1)
        prediction = model.predict(features)

        return jsonify({"SoC_prediction": float(prediction[0])})

    except Exception as e:
        
        return jsonify({"error": str(e)})

import os

if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    app.run(host="0.0.0.0", port=port)
