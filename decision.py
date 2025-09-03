# Import necessary libraries
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, ConfusionMatrixDisplay
from sklearn.impute import SimpleImputer
import warnings
warnings.filterwarnings('ignore')
import zipfile
import io
import requests

# Load the dataset (assuming we're using the Bank Marketing dataset)
try:
    # Try to load from a local file first
    df = pd.read_csv('bank.csv', sep=';')
    print("Dataset loaded from local file")
except FileNotFoundError:
    # If not found locally, download from UCI repository
    print("Downloading dataset from UCI repository...")
    url = "https://archive.ics.uci.edu/ml/machine-learning-databases/00222/bank.zip"
    
    # Download the zip file
    response = requests.get(url)
    zip_file = zipfile.ZipFile(io.BytesIO(response.content))
    
    # Extract the specific file we need (bank.csv)
    with zip_file.open('bank.csv') as f:
        df = pd.read_csv(f, sep=';')
    
    print("Dataset downloaded from UCI repository")

# Display basic information about the dataset
print("Dataset Shape:", df.shape)
print("\nFirst 5 rows:")
print(df.head())
print("\nDataset Information:")
print(df.info())
print("\nSummary Statistics:")
print(df.describe())

# Check for missing values
print("\nMissing Values:")
print(df.isnull().sum())

# The target variable is 'y' which indicates whether the client subscribed to a term deposit
print("\nTarget variable distribution:")
print(df['y'].value_counts())
print(f"Baseline accuracy: {max(df['y'].value_counts(normalize=True)):.2f}")

# Data Preprocessing

# Separate features and target
X = df.drop('y', axis=1)
y = df['y']

# Identify categorical and numerical columns
categorical_cols = X.select_dtypes(include=['object']).columns
numerical_cols = X.select_dtypes(include=['int64']).columns

print(f"\nCategorical columns: {list(categorical_cols)}")
print(f"Numerical columns: {list(numerical_cols)}")

# Encode categorical variables
label_encoders = {}
X_encoded = X.copy()

for col in categorical_cols:
    le = LabelEncoder()
    X_encoded[col] = le.fit_transform(X[col].astype(str))
    label_encoders[col] = le

# Encode target variable
y_encoded = LabelEncoder().fit_transform(y)

# Split the data into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(
    X_encoded, y_encoded, test_size=0.2, random_state=42, stratify=y_encoded
)

print(f"\nTraining set size: {X_train.shape}")
print(f"Testing set size: {X_test.shape}")

# Scale numerical features
scaler = StandardScaler()
X_train_scaled = X_train.copy()
X_test_scaled = X_test.copy()

X_train_scaled[numerical_cols] = scaler.fit_transform(X_train[numerical_cols])
X_test_scaled[numerical_cols] = scaler.transform(X_test[numerical_cols])

# Build and train the decision tree model
dt_model = DecisionTreeClassifier(random_state=42)
dt_model.fit(X_train_scaled, y_train)

# Make predictions
y_pred = dt_model.predict(X_test_scaled)

# Evaluate the model
accuracy = accuracy_score(y_test, y_pred)
print(f"\nDecision Tree Accuracy: {accuracy:.4f}")

print("\nClassification Report:")
print(classification_report(y_test, y_pred, target_names=['No', 'Yes']))

# Hyperparameter tuning with GridSearchCV
param_grid = {
    'max_depth': [3, 5, 7, 10, 15, None],
    'min_samples_split': [2, 5, 10, 20],
    'min_samples_leaf': [1, 2, 5, 10],
    'criterion': ['gini', 'entropy']
}

grid_search = GridSearchCV(
    DecisionTreeClassifier(random_state=42),
    param_grid,
    cv=5,
    scoring='accuracy',
    n_jobs=-1
)

grid_search.fit(X_train_scaled, y_train)

print("Best parameters found: ", grid_search.best_params_)
print(f"Best cross-validation score: {grid_search.best_score_:.4f}")

# Use the best model
best_dt_model = grid_search.best_estimator_
y_pred_best = best_dt_model.predict(X_test_scaled)

best_accuracy = accuracy_score(y_test, y_pred_best)
print(f"Tuned Decision Tree Accuracy: {best_accuracy:.4f}")

print("\nTuned Model Classification Report:")
print(classification_report(y_test, y_pred_best, target_names=['No', 'Yes']))

# Feature Importance
feature_importance = pd.DataFrame({
    'feature': X_encoded.columns,
    'importance': best_dt_model.feature_importances_
}).sort_values('importance', ascending=False)

print("\nFeature Importance:")
print(feature_importance)

# Visualization
plt.figure(figsize=(15, 10))

# Plot 1: Feature Importance
plt.subplot(2, 2, 1)
sns.barplot(x='importance', y='feature', data=feature_importance.head(10))
plt.title('Top 10 Feature Importance')
plt.tight_layout()

# Plot 2: Confusion Matrix
plt.subplot(2, 2, 2)
cm = confusion_matrix(y_test, y_pred_best)
disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=['No', 'Yes'])
disp.plot(cmap='Blues', ax=plt.gca())
plt.title('Confusion Matrix')

# Plot 3: Decision Tree Visualization (first 3 levels)
plt.subplot(2, 2, 3)
plot_tree(
    best_dt_model,
    feature_names=X_encoded.columns,
    class_names=['No', 'Yes'],
    filled=True,
    rounded=True,
    max_depth=3,
    fontsize=8
)
plt.title('Decision Tree (first 3 levels)')

# Plot 4: Target variable distribution
plt.subplot(2, 2, 4)
sns.countplot(x=y)
plt.title('Target Variable Distribution')
plt.xlabel('Subscribed to Term Deposit?')
plt.ylabel('Count')

plt.tight_layout()
plt.savefig('decision_tree_analysis.png', dpi=300)
plt.show()

# Additional analysis: Check performance on different customer segments
# For example, let's see how age affects the prediction
df['age_group'] = pd.cut(df['age'], bins=[0, 30, 40, 50, 60, 100], 
                         labels=['<30', '30-40', '40-50', '50-60', '60+'])

age_group_performance = df.groupby('age_group')['y'].value_counts(normalize=True).unstack()
print("\nSubscription Rate by Age Group:")
print(age_group_performance)

# Save the model and preprocessing objects for future use
import joblib

model_data = {
    'model': best_dt_model,
    'label_encoders': label_encoders,
    'scaler': scaler,
    'feature_names': list(X_encoded.columns)
}

joblib.dump(model_data, 'bank_marketing_model.pkl')
print("\nModel saved as 'bank_marketing_model.pkl'")