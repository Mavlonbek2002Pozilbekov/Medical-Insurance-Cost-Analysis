import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import r2_score

# Load data
df = pd.read_csv('r"C:\Users\user\OneDrive\Documents\GitHub\insurance.csv')

# 1. Basic Data Info
print("=== BASIC DATA INFO ===")
print(f"Shape: {df.shape}")
print(f"Columns: {df.columns.tolist()}")
print("\nFirst 5 rows:")
print(df.head())

# 2. Simple Visualizations
plt.figure(figsize=(15, 10))

# Age distribution
plt.subplot(2, 3, 1)
plt.hist(df['age'], bins=20, color='blue', alpha=0.7)
plt.title('Age Distribution')
plt.xlabel('Age')

# BMI distribution
plt.subplot(2, 3, 2)
plt.hist(df['bmi'], bins=20, color='green', alpha=0.7)
plt.title('BMI Distribution')
plt.xlabel('BMI')

# Charges distribution
plt.subplot(2, 3, 3)
plt.hist(df['charges'], bins=30, color='red', alpha=0.7)
plt.title('Insurance Charges')
plt.xlabel('Charges ($)')

# Smoker vs Non-smoker charges
plt.subplot(2, 3, 4)
df.boxplot(column='charges', by='smoker')
plt.title('Charges by Smoking Status')

# Region comparison
plt.subplot(2, 3, 5)
df.groupby('region')['charges'].mean().plot(kind='bar')
plt.title('Average Charges by Region')
plt.xticks(rotation=45)

# Children count
plt.subplot(2, 3, 6)
df['children'].value_counts().sort_index().plot(kind='bar')
plt.title('Number of Children')
plt.xlabel('Children Count')

plt.tight_layout()
plt.show()

# 3. Data Preparation for ML
# Convert categorical to numerical
df_ml = df.copy()
df_ml['sex'] = df_ml['sex'].map({'male': 0, 'female': 1})
df_ml['smoker'] = df_ml['smoker'].map({'no': 0, 'yes': 1})
df_ml = pd.get_dummies(df_ml, columns=['region'])

# Prepare features and target
X = df_ml.drop('charges', axis=1)
y = df_ml['charges']

# Split data
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# 4. Train Model
print("\n=== MACHINE LEARNING ===")
model = RandomForestRegressor(n_estimators=100, random_state=42)
model.fit(X_train, y_train)

# Predictions
y_pred = model.predict(X_test)

# Model performance
r2 = r2_score(y_test, y_pred)
rmse = np.sqrt(np.mean((y_test - y_pred) ** 2))

print(f"R² Score: {r2:.3f}")
print(f"RMSE: ${rmse:,.0f}")

# 5. Feature Importance
feature_importance = pd.DataFrame({
    'feature': X.columns,
    'importance': model.feature_importances_
}).sort_values('importance', ascending=False)

print("\n=== FEATURE IMPORTANCE ===")
print(feature_importance)

# Plot feature importance
plt.figure(figsize=(10, 6))
sns.barplot(data=feature_importance, x='importance', y='feature')
plt.title('Feature Importance')
plt.tight_layout()
plt.show()

# 6. Key Insights
print("\n=== KEY INSIGHTS ===")

# Smoking impact
smoker_mean = df[df['smoker'] == 'yes']['charges'].mean()
non_smoker_mean = df[df['smoker'] == 'no']['charges'].mean()
print(f"Smokers pay {smoker_mean/non_smoker_mean:.1f}x more")

# Age correlation
age_corr = df['age'].corr(df['charges'])
print(f"Age-Charges correlation: {age_corr:.3f}")

# BMI impact
high_bmi = df[df['bmi'] > 30]['charges'].mean()
normal_bmi = df[df['bmi'] <= 30]['charges'].mean()
print(f"High BMI (>30) pays {high_bmi/normal_bmi:.1f}x more")

print("\n=== ANALYSIS COMPLETE ===")