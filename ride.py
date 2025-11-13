import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, r2_score

# Load Data
df = pd.read_csv("/content/train_revised.csv")

# Convert travel_date to datetime
df['travel_date'] = pd.to_datetime(df['travel_date'], format="%d-%m-%y")

# Aggregate to ride level
ride_df = df.groupby(['ride_id', 'travel_date', 'travel_time', 'travel_from', 'travel_to', 'car_type', 'max_capacity']).agg(
    seats_sold=('seat_number', 'count')
).reset_index()

# Feature Engineering: extract date parts
ride_df['day_of_week'] = ride_df['travel_date'].dt.dayofweek
ride_df['month'] = ride_df['travel_date'].dt.month

# Encode categorical features
categorical_cols = ['travel_time', 'travel_from', 'travel_to', 'car_type']
le = LabelEncoder()
for col in categorical_cols:
    ride_df[col] = le.fit_transform(ride_df[col])

# Features and Target
X = ride_df.drop(columns=['seats_sold', 'ride_id', 'travel_date'])
y = ride_df['seats_sold']

# Train-Test Split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Model
model = RandomForestRegressor(n_estimators=100, random_state=42)
model.fit(X_train, y_train)

# Predictions & Evaluation
y_pred = model.predict(X_test)
rmse = np.sqrt(mean_squared_error(y_test, y_pred))
r2 = r2_score(y_test, y_pred)

print(f"RMSE: {rmse:.2f}")
print(f"R² Score: {r2:.2f}")

# Feature Importance
feat_importances = pd.Series(model.feature_importances_, index=X.columns)
feat_importances.nlargest(10).plot(kind='barh', title="Feature Importances")
plt.tight_layout()
plt.show()

 
