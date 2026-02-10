import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
import joblib
# load dataset
data = pd.read_csv("dataset.csv")

# features and target
X = data[["study_hours", "attendance", "assignments", "previous_score"]]
y = data["final_score"]

# split data
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)

# train model
model = LinearRegression()
model.fit(X_train, y_train)

# test accuracy
score = model.score(X_test, y_test)
print("Model Accuracy:", score)

joblib.dump(model,"model.pkl")
print("Model saved as model.pkl")