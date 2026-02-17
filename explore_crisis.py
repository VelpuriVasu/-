import pandas as pd

data = pd.read_csv("patient_data.csv")
data['Stages'] = data['Stages'].str.strip()
data['Stages'] = data['Stages'].replace({
    'HYPERTENSIVE CRISI': 'HYPERTENSIVE CRISIS',
    'HYPERTENSION (Stage-2).': 'HYPERTENSION (Stage-2)'
})

crisis_patients = data[data['Stages'] == 'HYPERTENSIVE CRISIS']
print("CRISIS patients in dataset:")
print(crisis_patients)
