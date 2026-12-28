# HeartHealthAI: The Cardio-Computational Matrix

Flask web app that estimates 10-year coronary heart disease risk from the Framingham data, using a soft voting ensemble of Logistic Regression and Random Forest.

## Results (80:20 split, random_state=42)
Accuracy 85.85%, ROC-AUC 0.698, recall 5.69%. Recall is low because of class imbalance, so this is an academic demo and not a medical tool.

## Run locally
    pip install -r requirements.txt
    python app.py
