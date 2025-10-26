# ============================
# app.py
# ============================

from flask import Flask, render_template, request
import pandas as pd
import joblib

app = Flask(__name__)

# Load trained models
basic_model = joblib.load("basic_heart_model.pkl")
detailed_model = joblib.load("detailed_heart_model.pkl")

@app.route("/")
def home():
    return render_template("index.html")
@app.route("/recemenditions")
def recemenditions():
    return render_template("recemenditions.html")

@app.route("/basic_form")
def basic_form():
    return render_template("basic_form.html")

@app.route("/detailed_form")
def detailed_form():
    return render_template("detailed_form.html")

@app.route("/predict_basic", methods=["POST"])
def predict_basic():
    features = [
        int(request.form["age"]),
        int(request.form["sex"]),
        int(request.form["cp"]),
        int(request.form["fbs"]),
        int(request.form["exang"])
    ]
    df = pd.DataFrame([features], columns=["age", "sex", "cp", "fbs", "exang"])
    pred = basic_model.predict(df)[0]
    result = "⚠️ Patient is at risk of Heart Disease!" if pred == 1 else "✅ Patient is NOT at risk of Heart Disease."
    return render_template("results.html", model="Basic Model", result=result)
    

    
@app.route("/predict_detailed", methods=["POST"])
def predict_detailed():
    features = [
        int(request.form["age"]),
        int(request.form["sex"]),
        int(request.form["cp"]),
        int(request.form["trestbps"]),
        int(request.form["chol"]),
        int(request.form["fbs"]),
        int(request.form["restecg"]),
        int(request.form["thalach"]),
        int(request.form["exang"]),
        float(request.form["oldpeak"]),
        int(request.form["slope"]),
        int(request.form["ca"]),
        int(request.form["thal"])
    ]
    df = pd.DataFrame([features], columns=[
        "age","sex","cp","trestbps","chol","fbs","restecg",
        "thalach","exang","oldpeak","slope","ca","thal"
    ])
    pred = detailed_model.predict(df)[0]
    result = "⚠️ Patient is at risk of Heart Disease!" if pred == 1 else "✅ Patient is NOT at risk of Heart Disease."
    return render_template("results.html", model="Detailed Model", result=result)

if __name__ == "__main__":
    app.run(debug=True)
