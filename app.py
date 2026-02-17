from flask import Flask, render_template, request, jsonify
import joblib
import numpy as np
import os

app = Flask(__name__)

try:
    model = joblib.load("hypertension_model.pkl")
    scaler = joblib.load("scaler.pkl")
except:
    model = None
    scaler = None

@app.route("/")
def home():
    return render_template("index.html")


# ================= PREDICTION =================
@app.route("/predict", methods=["POST"])
def predict():
    try:
        if not model or not scaler:
            return jsonify({"error":"Model not loaded"}), 500
        
        data = request.get_json() or {}

        features = [
            float(data.get("age", 0)),
            float(data.get("gender", 0)),
            float(data.get("weight", 0)),
            float(data.get("smoking", 0)),
            float(data.get("diabetes", 0)),
            float(data.get("systolic", 0)),
            float(data.get("diastolic", 0))
        ]

        arr = np.array(features).reshape(1, -1)
        arr = scaler.transform(arr)

        pred = model.predict(arr)[0]
        prob = model.predict_proba(arr)[0][1]

        if pred == 1:
            result = "High Risk"
            advice = "⚠️ Consult a doctor, reduce salt intake, exercise regularly, manage stress."
            severity = "Severe"
        else:
            result = "Low Risk"
            advice = "✅ Maintain healthy lifestyle with regular exercise and balanced diet."
            severity = "Mild"

        return jsonify({
            "prediction": result,
            "probability": round(prob * 100, 2),
            "advice": advice,
            "age": data.get("age"),
            "systolic": data.get("systolic"),
            "diastolic": data.get("diastolic")
        })
    except Exception as e:
        return jsonify({"error": f"Error: {str(e)}"}), 400


# ================= CHATBOT =================
@app.route("/chat", methods=["POST"])
def chat():
    try:
        data = request.get_json() or {}
        msg = data.get("message", "").lower().strip()
        health_data = data.get("health_data", {})

        if not msg:
            return jsonify({"reply": "Please ask me something!"})

        # Context-aware responses based on health data
        age = health_data.get("age")
        systolic = health_data.get("systolic")
        diastolic = health_data.get("diastolic")
        probability = health_data.get("probability")

        # Response logic
        reply = ""
        if any(x in msg for x in ["hello", "hi", "hey"]):
            reply = "👋 Hello! I'm your health assistant. Ask me about hypertension, health tips, or blood pressure."
        elif any(x in msg for x in ["what is hypertension", "hypertension", "high blood pressure"]):
            reply = "Hypertension is high blood pressure (BP > 140/90). It increases heart disease risk. Regular exercise, low salt diet, and stress management help."
        elif any(x in msg for x in ["normal bp", "what is normal", "bp range"]):
            reply = "Normal BP: <120/80 mmHg | Elevated: 120-129/<80 | Stage 1: 130-139/80-89 | Stage 2: ≥140/≥90"
        elif any(x in msg for x in ["diet", "food", "eat"]):
            reply = "🥗 Tips: Reduce salt, avoid processed foods, eat fruits/vegetables, limit caffeine and alcohol, increase potassium."
        elif any(x in msg for x in ["exercise", "workout", "activity"]):
            reply = "💪 Exercise 150min/week of moderate activity. Walking, swimming, yoga help. Always consult doctor first."
        elif any(x in msg for x in ["medicine", "medication", "drug"]):
            reply = "💊 Medications vary by condition. Consult a healthcare professional for proper prescription."
        elif any(x in msg for x in ["my result", "my risk", "my prediction"]):
            if probability is not None:
                reply = f"Your current risk level is {probability}%. Based on your age ({age}) and BP ({systolic}/{diastolic}), focus on lifestyle changes."
            else:
                reply = "Please fill the assessment form first to get your personalized risk analysis."
        elif any(x in msg for x in ["stress", "anxiety"]):
            reply = "Stress increases BP. Try meditation, deep breathing, yoga, or outdoor activities. 7-9 hours sleep is also important."
        else:
            reply = "I can help with hypertension info, diet tips, exercise advice, or lifestyle changes. Ask away!"

        return jsonify({"reply": reply})
    except Exception as e:
        return jsonify({"reply": f"Error: {str(e)}"})


if __name__ == "__main__":
    app.run(debug=True)
