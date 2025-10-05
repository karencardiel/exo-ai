# app.py
from flask import Flask, render_template, request
import joblib
import numpy as np

app = Flask(__name__)

# Cargar modelo y scaler
model = joblib.load('model/exoplanet_model.pkl')
scaler = joblib.load('model/scaler.pkl')

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    try:
        period = float(request.form['period'])
        duration = float(request.form['duration'])
        radius = float(request.form['radius'])
        temp = float(request.form['temp'])
        depth = float(request.form['depth'])

        features = np.array([[period, duration, radius, temp, depth]])
        features_scaled = scaler.transform(features)
        prediction = model.predict(features_scaled)[0]

        return render_template('index.html', result=prediction)

    except Exception as e:
        return render_template('index.html', result=f"Error: {str(e)}")

if __name__ == '__main__':
    app.run(debug=True, port=5001) 