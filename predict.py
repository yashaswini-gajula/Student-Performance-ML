import pandas as pd
import joblib

# load trained model
model = joblib.load("model.pkl")

print("\nStudent Performance Predictor\n")

study_hours = float(input("Enter study hours: "))
attendance = float(input("Enter attendance percentage: "))
assignments = float(input("Enter assignment score: "))
previous_score = float(input("Enter previous score: "))

data = pd.DataFrame(
    [[study_hours, attendance, assignments, previous_score]],
    columns=["study_hours", "attendance", "assignments", "previous_score"]
)

prediction = model.predict(data)

print(f"\nPredicted Final Score: {prediction[0]:.2f}")
