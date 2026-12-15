import pandas as pd
import numpy as np

# Load dataset
df = pd.read_csv('employee_income.csv')

print("Shape:", df.shape)
print("\nData Types & Non-Nulls:")
print(df.info())
print("\nMissing Values:\n", df.isnull().sum())
print("\nDuplicate Rows:", df.duplicated().sum())
print("\nSummary Statistics:\n", df.describe())
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler

# 1. Load dataset
df = pd.read_csv('employee_income.csv')

# 2. Basic cleaning
df = df.drop_duplicates()

# Optional: uncomment to remove synthetic rows where age - experience < 18
# df = df[(df['age'] - df['experience']) >= 18]

# 3. Separate features (X) and target (y)
X = df[['age', 'experience']]
y = df['income']

# 4. Split into training (80%) and testing (20%) sets
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# 5. Build preprocessing pipeline
preprocessor = Pipeline(steps=[
    ('imputer', SimpleImputer(strategy='median')),  # Safeguard for future missing values
    ('scaler', StandardScaler())                    # Standardize to mean=0, std=1
])

# 6. Fit on training data and transform both sets
X_train_processed = preprocessor.fit_transform(X_train)
X_test_processed = preprocessor.transform(X_test)

# 7. Export preprocessed datasets (optional)
train_out = pd.DataFrame(X_train_processed, columns=['age_scaled', 'experience_scaled'])
train_out['income'] = y_train.values
train_out.to_csv('train_preprocessed.csv', index=False)

test_out = pd.DataFrame(X_test_processed, columns=['age_scaled', 'experience_scaled'])
test_out['income'] = y_test.values
test_out.to_csv('test_preprocessed.csv', index=False)
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# 1. Load dataset
df = pd.read_csv('employee_income.csv')
X = df[['age', 'experience']]
y = df['income']

# 2. Train-Test Split (80% train, 20% test)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# 3. Combine Preprocessing + Multiple Linear Regression into one Pipeline
model_pipeline = Pipeline(steps=[
    ('scaler', StandardScaler()),
    ('regressor', LinearRegression())
])

# 4. Train the model
model_pipeline.fit(X_train, y_train)

# 5. Predict on the test set
y_pred = model_pipeline.predict(X_test)

# 6. Evaluate performance
mae = mean_absolute_error(y_test, y_pred)
rmse = np.sqrt(mean_squared_error(y_test, y_pred))
r2 = r2_score(y_test, y_pred)

print(f"MAE:  ${mae:,.2f}")
print(f"RMSE: ${rmse:,.2f}")
print(f"R²:   {r2:.4f}")

# 7. Inspect learned parameters (standardized scale)
reg = model_pipeline.named_steps['regressor']
print(f"Intercept: ${reg.intercept_:,.2f}")
print(f"Coefficients (age, experience): {reg.coef_}")

# 8. Predict income for a new employee (e.g., Age 35, Experience 8 years)
new_employee = pd.DataFrame({'age': [35], 'experience': [8]})
predicted_salary = model_pipeline.predict(new_employee)[0]
print(f"Predicted Income (Age 35, 8 yrs exp): ${predicted_salary:,.2f}")
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LinearRegression

# Load and split data
df = pd.read_csv('employee_income.csv')
X = df[['age', 'experience']]
y = df['income']

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Build and fit pipeline
model_pipeline = Pipeline([
    ('scaler', StandardScaler()),
    ('regressor', LinearRegression())
])
model_pipeline.fit(X_train, y_train)

# Predict on test set
test_preds = model_pipeline.predict(X_test)
results = X_test.copy()
results['actual_income'] = y_test
results['predicted_income'] = np.round(test_preds, 2)
results['error'] = np.round(results['actual_income'] - results['predicted_income'], 2)
print(results)

# Predict on new employee data
new_data = pd.DataFrame({
    'age': [25, 35, 45, 55],
    'experience': [2, 8, 12, 14]
})
new_data['predicted_income'] = np.round(model_pipeline.predict(new_data), 2)
print("\nNew Employee Predictions:")
print(new_data)