from flask import Flask, render_template, request, jsonify
import pickle
import numpy as np
import pandas as pd

app = Flask(__name__)

model = pickle.load(open("impulse_model.pkl", "rb"))
metrics = pickle.load(open("metrics.pkl", "rb"))
feature_importance = pd.read_csv("feature_importance.csv")

# Categories used in training
CATEGORIES = ["Shopping","Entertainment","Food","Travel","Bills","Groceries"]

@app.route("/")
def home():
    return render_template("dashboard.html")

@app.route("/metrics")
def get_metrics():
    return jsonify(metrics)

@app.route("/importance")
def importance():
    return feature_importance.head(5).to_json(orient="records")

@app.route("/predict", methods=["POST"])
def predict():

    data = request.get_json()

    # Base numeric features
    feature_list = [
        float(data["age"]),
        float(data["income"]),
        float(data["avg_spend"]),
        float(data["amount"]),
        float(data["balance"]),
        float(data["gap"]),
        float(data["day"]),
        int(data["weekend"]),
        int(data["latenight"])
    ]

    # One-hot category features
    for cat in CATEGORIES:
        if data["category"] == cat:
            feature_list.append(1)
        else:
            feature_list.append(0)

    features = np.array([feature_list])

    prob = model.predict_proba(features)[0][1]

    # Smooth score
    risk_score = (1 / (1 + np.exp(-6*(prob - 0.5)))) * 100
    risk_score = min(round(risk_score, 2), 95)

    confidence = round(abs(prob - 0.5) * 2 * 100, 2)

    if risk_score < 40:
        risk_level = "Low"
    elif risk_score < 70:
        risk_level = "Moderate"
    else:
        risk_level = "High"

    # Behaviour Profile
    if int(data["latenight"]) == 1 and int(data["weekend"]) == 1:
        profile = "Late-Night Emotional Spender"
    elif float(data["amount"]) > float(data["income"]) * 0.4:
        profile = "High-Value Impulse Buyer"
    elif float(data["balance"]) < float(data["income"]) * 0.2:
        profile = "Liquidity-Stressed Spender"
    elif int(data["day"]) > 25:
        profile = "End-of-Month Overspender"
    else:
        profile = "Controlled Spender"

    triggers = []

    if int(data["latenight"]) == 1:
        triggers.append("Late-night transaction")

    if int(data["weekend"]) == 1:
        triggers.append("Weekend emotional spending")

    if float(data["balance"]) < float(data["income"]) * 0.2:
        triggers.append("Low balance stress")

    if int(data["day"]) > 25:
        triggers.append("End-of-month behaviour")

    if float(data["amount"]) > float(data["income"]) * 0.4:
        triggers.append("High transaction-to-income ratio")

    if not triggers:
        triggers.append("No major behavioural triggers detected")

    if risk_level == "High":
        nudge = "Pause 24 hours before making this purchase."
    elif risk_level == "Moderate":
        nudge = "Re-evaluate necessity and compare alternatives."
    else:
        nudge = "Purchase behaviour appears financially stable."

    return jsonify({
        "risk_score": risk_score,
        "risk_level": risk_level,
        "confidence": confidence,
        "profile": profile,
        "triggers": triggers,
        "nudge": nudge
    })

if __name__ == "__main__":
    app.run(debug=True)