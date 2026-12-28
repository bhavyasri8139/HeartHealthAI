from flask import Flask, render_template, request
import numpy as np
import pickle
import os

app = Flask(__name__)

def load_model():
    base_path = os.path.dirname(os.path.abspath(__file__))
    model_path = os.path.join(base_path, 'model.pkl')
    if not os.path.exists(model_path):
        return None
    try:
        with open(model_path, 'rb') as f:
            return pickle.load(f, encoding='latin1')
    except Exception as e:
        print(f"Model Load Error: {e}")
        return None

model = load_model()

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    if model is None:
        return "<h3>Error: model.pkl missing. Run create_model.py first!</h3>"

    try:
        # 1. Capture the 10 Clinical Features
        data = {
            "gender": float(request.form.get('gender', 0)),
            "age": float(request.form.get('age', 0)),
            "cigs": float(request.form.get('cigs', 0)),
            "bp_med": float(request.form.get('bp_med', 0)),
            "chol": float(request.form.get('chol', 0)),
            "sys_bp": float(request.form.get('sys_bp', 0)),
            "dia_bp": float(request.form.get('dia_bp', 0)),
            "bmi": float(request.form.get('bmi', 0)),
            "heart_rate": float(request.form.get('heart_rate', 70)),
            "glucose": float(request.form.get('glucose', 0))
        }

        # 2. Features list in EXACT order as create_model.py
        features = [
            data["gender"], data["age"], data["cigs"], data["bp_med"],
            data["chol"], data["sys_bp"], data["dia_bp"], data["bmi"],
            data["heart_rate"], data["glucose"]
        ]

        final_features = np.array(features).reshape(1, -1)
        
        # 3. Calculate Risk
        prediction_proba = model.predict_proba(final_features)
        prob = round(prediction_proba[0][1] * 100, 2)

        # 4. Chart Data
        chart_labels = ["Age", "Cigs", "Chol", "SysBP", "DiaBP", "BMI", "Heart Rate", "Glucose"]
        chart_values = [data["age"], data["cigs"], data["chol"], data["sys_bp"], 
                        data["dia_bp"], data["bmi"], data["heart_rate"], data["glucose"]]

        return render_template('index.html', prediction_text=True, probability=prob,
                               chart_labels=chart_labels, chart_values=chart_values)

    except Exception as e:
        return f"<h3>Processing Error: {str(e)}</h3><a href='/'>Back</a>"

if __name__ == "__main__":
    app.run(debug=False)