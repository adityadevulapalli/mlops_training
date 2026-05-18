import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score
import joblib
import matplotlib.pyplot as plt
import seaborn as sns

# Load the dataset
df = pd.read_csv('defects_data.csv')

# --- 1. Exploratory Data Analysis (EDA) ---

print("Data Head:")
print(df.head())
print("\nData Info:")
df.info()
print("\nMissing Values:")
print(df.isnull().sum())
print("\nTarget Variable Distribution (Severity):")
print(df['severity'].value_counts())

# --- 2. Feature Engineering ---

# Convert 'defect_date' to datetime and extract features
df['defect_date'] = pd.to_datetime(df['defect_date'])
df['defect_month'] = df['defect_date'].dt.month
df['defect_day'] = df['defect_date'].dt.day
df = df.drop('defect_date', axis=1)

# Define features and target
X = df.drop(['defect_id', 'severity'], axis=1)
y = df['severity']

# Identify categorical and numerical features
categorical_features = ['defect_type', 'defect_location', 'inspection_method']
numerical_features = ['product_id', 'repair_cost', 'defect_month', 'defect_day']

# Create preprocessing pipelines for numerical and categorical features
numerical_transformer = StandardScaler()
categorical_transformer = OneHotEncoder(handle_unknown='ignore')

# Create a preprocessor object using ColumnTransformer
preprocessor = ColumnTransformer(
    transformers=[
        ('num', numerical_transformer, numerical_features),
        ('cat', categorical_transformer, categorical_features)
    ])

# --- 3. Train-Test Split ---

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# --- 4. Model Training and Evaluation ---

# Define models to train
models = {
    'Logistic Regression': LogisticRegression(max_iter=1000),
    'Random Forest': RandomForestClassifier(random_state=42),
    'Gradient Boosting': GradientBoostingClassifier(random_state=42),
    'SVM': SVC(random_state=42)
}

best_model = None
best_accuracy = 0.0

for name, model in models.items():
    # Create a pipeline that preprocesses the data and then trains the model
    pipeline = Pipeline(steps=[('preprocessor', preprocessor),
                               ('classifier', model)])

    # Train the model
    pipeline.fit(X_train, y_train)

    # Make predictions on the test set
    y_pred = pipeline.predict(X_test)

    # Calculate accuracy
    accuracy = accuracy_score(y_test, y_pred)
    print(f"\nModel: {name}")
    print(f"Accuracy: {accuracy:.4f}")

    # Check if this is the best model so far
    if accuracy > best_accuracy:
        best_accuracy = accuracy
        best_model = pipeline

print(f"\nBest model is: {type(best_model.named_steps['classifier']).__name__} with an accuracy of {best_accuracy:.4f}")

# --- 5. Save the Best Model ---

joblib.dump(best_model, 'best_model.pkl')
print("\nBest model saved to best_model.pkl")

# --- Visualizations ---
# Set the style of seaborn
sns.set(style="whitegrid")

# Plot the distribution of the target variable 'severity'
plt.figure(figsize=(10, 6))
sns.countplot(x='severity', data=df, palette='viridis')
plt.title('Distribution of Defect Severity', fontsize=16)
plt.xlabel('Severity', fontsize=12)
plt.ylabel('Count', fontsize=12)
plt.show()

# Plot the relationship between 'defect_type' and 'severity'
plt.figure(figsize=(12, 7))
sns.countplot(x='defect_type', hue='severity', data=df, palette='plasma')
plt.title('Defect Type vs. Severity', fontsize=16)
plt.xlabel('Defect Type', fontsize=12)
plt.ylabel('Count', fontsize=12)
plt.xticks(rotation=45)
plt.legend(title='Severity')
plt.show()

# Plot the relationship between 'inspection_method' and 'severity'
plt.figure(figsize=(12, 7))
sns.countplot(x='inspection_method', hue='severity', data=df, palette='magma')
plt.title('Inspection Method vs. Severity', fontsize=16)
plt.xlabel('Inspection Method', fontsize=12)
plt.ylabel('Count', fontsize=12)
plt.xticks(rotation=45)
plt.legend(title='Severity')
plt.show()
