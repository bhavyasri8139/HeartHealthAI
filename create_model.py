import pandas as pd
import pickle

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.impute import SimpleImputer
from sklearn.ensemble import RandomForestClassifier
from sklearn.ensemble import VotingClassifier

# Evaluation Metrics
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

# 1. Load Dataset
data = pd.read_csv('framingham.csv')

# 2. Drop unwanted columns
cols_to_drop = [
    'education',
    'currentSmoker',
    'prevalentStroke',
    'prevalentHyp',
    'diabetes'
]

data_reduced = data.drop(columns=cols_to_drop)

# 3. Handle Missing Values
imputer = SimpleImputer(strategy='mean')

data_imputed = pd.DataFrame(
    imputer.fit_transform(data_reduced),
    columns=data_reduced.columns
)

# 4. Separate Features and Target
X = data_imputed.drop('TenYearCHD', axis=1)
y = data_imputed['TenYearCHD']

# 5. Split Dataset
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)


# LOGISTIC REGRESSION MODEL


lr_model = LogisticRegression(max_iter=1000)
lr_model.fit(X_train, y_train)

# Predictions
lr_pred = lr_model.predict(X_test)

# Accuracy
lr_accuracy = accuracy_score(y_test, lr_pred)

print("\n==============================")
print("LOGISTIC REGRESSION RESULTS")
print("==============================")

print("\n✅ ACCURACY:")
print(round(lr_accuracy * 100, 2), "%")

print("\n✅ CONFUSION MATRIX:")
print(confusion_matrix(y_test, lr_pred))

print("\n✅ CLASSIFICATION REPORT:")
print(classification_report(y_test, lr_pred))


# RANDOM FOREST MODEL


rf_model = RandomForestClassifier(random_state=42)
rf_model.fit(X_train, y_train)

# Predictions
rf_pred = rf_model.predict(X_test)

# Accuracy
rf_accuracy = accuracy_score(y_test, rf_pred)

print("\n==============================")
print("RANDOM FOREST RESULTS")
print("==============================")

print("\n✅ ACCURACY:")
print(round(rf_accuracy * 100, 2), "%")

print("\n✅ CONFUSION MATRIX:")
print(confusion_matrix(y_test, rf_pred))

print("\n✅ CLASSIFICATION REPORT:")
print(classification_report(y_test, rf_pred))

# ============================================
# VOTING CLASSIFIER (HYBRID MODEL)
# ============================================

voting_model = VotingClassifier(
    estimators=[
        ('lr', lr_model),
        ('rf', rf_model)
    ],
    voting='soft'
)

voting_model.fit(X_train, y_train)

# Predictions
voting_pred = voting_model.predict(X_test)

# Accuracy
voting_accuracy = accuracy_score(y_test, voting_pred)

print("\n==============================")
print("VOTING CLASSIFIER RESULTS")
print("==============================")

print("\n✅ ACCURACY:")
print(round(voting_accuracy * 100, 2), "%")

print("\n✅ CONFUSION MATRIX:")
print(confusion_matrix(y_test, voting_pred))

print("\n✅ CLASSIFICATION REPORT:")
print(classification_report(y_test, voting_pred))


# SAVE BEST MODEL

# ============================================
# SELECT BEST MODEL
# ================================
# 
#============

best_model = lr_model
best_accuracy = lr_accuracy
best_model_name = "Logistic Regression"

if rf_accuracy > best_accuracy:
    best_model = rf_model
    best_accuracy = rf_accuracy
    best_model_name = "Random Forest"

if voting_accuracy > best_accuracy:
    best_model = voting_model
    best_accuracy = voting_accuracy
    best_model_name = "Voting Classifier"

# Save Best Model
with open('model.pkl', 'wb') as f:
    pickle.dump(best_model, f)

print(f"\n✅ BEST MODEL: {best_model_name}")
print("✅ SUCCESS: Best model saved as model.pkl")
