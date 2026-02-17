import pandas as pd
import joblib

# Load model, target encoder, and training columns
model = joblib.load("bp_model.pkl")
le_target = joblib.load("target_encoder.pkl")
X_train_columns = joblib.load("bp_model_columns.pkl")

# Example new patient data (fill realistic values)
new_data = pd.DataFrame({
    'Age': [80, 55, 70],              
    'Gender': ['Male', 'Female', 'Male'],
    'Weight': [60, 20, 100],          
    'Height': [160, 165, 170],
    'BreathShortness': ['No', 'Yes', 'No']
})

# --- PREPROCESSING ---
# Uncomment this if your training data used Age buckets
def bucket_age(age):
     if age <= 34: return '18-34'
     elif age <= 50: return '35-50'
     elif age <= 64: return '51-64'
     else: return '65+'
new_data['Age'] = new_data['Age'].apply(bucket_age)



# Convert categorical features to numeric
new_data = pd.get_dummies(new_data)

# Align columns with training data
new_data = new_data.reindex(columns=X_train_columns, fill_value=0)

# Predict
prediction = model.predict(new_data)
stages = le_target.inverse_transform(prediction)

# Print results clearly
for i, stage in enumerate(stages):
    print(f"Patient {i+1} predicted stage: {stage}")
