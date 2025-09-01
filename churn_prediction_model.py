
import pandas as pd
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
import joblib

# Load the data
df = pd.read_csv("/content/Bank Customer Churn Prediction - Bank Customer Churn Prediction.csv")

# Preprocess the data
df = df.drop('customer_id', axis=1)
le = LabelEncoder()
df['country'] = le.fit_transform(df['country'])
df['gender'] = le.fit_transform(df['gender'])

# Prepare data for scaling and training
X = df.drop('churn', axis=1)
y = df['churn']
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Scale the data
std = StandardScaler()
X_train_scaled = std.fit_transform(X_train)
X_test_scaled = std.transform(X_test)

# Train the model
clS = LogisticRegression()
clS.fit(X_train_scaled, y_train)

# Save the scaler and the model
joblib.dump(std, 'model/scaler.pkl')
joblib.dump(clS, 'model/logistic_regression_model.pkl')

print("Model and scaler saved successfully in the 'model' directory.")
