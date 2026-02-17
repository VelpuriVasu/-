import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, accuracy_score
import joblib

# -------------------
# 1️⃣ Load dataset
# -------------------
data = pd.read_csv("patient_data.csv")

# -------------------
# 2️⃣ Clean target labels
# -------------------
data['Stages'] = data['Stages'].str.strip()  # Remove extra spaces
data['Stages'] = data['Stages'].replace({
    'HYPERTENSIVE CRISI': 'HYPERTENSIVE CRISIS',
    'HYPERTENSION (Stage-2).': 'HYPERTENSION (Stage-2)'
})

# Show class distribution
print("Class distribution after cleaning:")
print(data['Stages'].value_counts())

# -------------------
# 3️⃣ Separate features and target
# -------------------
X = data.drop("Stages", axis=1)  # Features
y = data["Stages"]               # Target

# Encode target
le_target = LabelEncoder()
y = le_target.fit_transform(y)

# Convert categorical features to numeric using one-hot encoding
X = pd.get_dummies(X)

# -------------------
# 4️⃣ Split dataset
# -------------------
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Save training columns for later
joblib.dump(X_train.columns, "bp_model_columns.pkl")

# -------------------
# 5️⃣ Train Random Forest with class balancing
# -------------------
model = RandomForestClassifier(n_estimators=100, random_state=42, class_weight='balanced')
model.fit(X_train, y_train)

# -------------------
# 6️⃣ Evaluate model on test set
# -------------------
y_pred = model.predict(X_test)
accuracy = accuracy_score(y_test, y_pred)
print(f"\nTest Accuracy: {accuracy:.4f}\n")

print("Classification Report:")
print(classification_report(y_test, y_pred, target_names=le_target.classes_))

# -------------------
# 7️⃣ Save model and encoders
# -------------------
joblib.dump(model, "bp_model.pkl")
joblib.dump(le_target, "target_encoder.pkl")

print("Model trained and saved successfully 🔥")
