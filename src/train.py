
import pandas as pd
import joblib

from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.feature_selection import RFE
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score

from preprocessing import create_preprocessor


# Project paths
project_root = Path(__file__).resolve().parent.parent

data_path = project_root / "data" / "Huntington_Disease_Dataset.csv"
model_path = project_root / "models" / "huntington_disease_pipeline.joblib"


# Load dataset
df = pd.read_csv(data_path)

# Rename column
df = df.rename(columns={"Gene/Factor": "Gene_Factor"})

# Separate input and target
X = df.drop(columns=[
    "Patient_ID",
    "Random_Protein_Sequence",
    "Random_Gene_Sequence",
    "Disease_Stage"
])

y = df["Disease_Stage"]


# Encode target variable
target_mapping = {
    "Pre-Symptomatic": 0,
    "Early": 1,
    "Middle": 2,
    "Late": 3
}

y = y.map(target_mapping)


# Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)


# Create RFE estimator
rfe_estimator = LogisticRegression(
    max_iter=1000,
    random_state=42
)

feature_selector = RFE(
    estimator=rfe_estimator,
    n_features_to_select=15,
    step=1
)


# Optimized Random Forest
final_model = RandomForestClassifier(
    n_estimators=100,
    max_depth=20,
    min_samples_split=2,
    min_samples_leaf=2,
    random_state=42,
    n_jobs=-1
)


# Build complete ML pipeline
final_pipeline = Pipeline([
    ("preprocessing", create_preprocessor()),
    ("feature_selection", feature_selector),
    ("classifier", final_model)
])


# Train pipeline
final_pipeline.fit(X_train, y_train)


# Evaluate model
y_pred = final_pipeline.predict(X_test)

accuracy = accuracy_score(y_test, y_pred)

print("Model Training Completed!")
print("Training Shape:", X_train.shape)
print("Testing Shape:", X_test.shape)
print("Selected Features:", feature_selector.n_features_)
print("Test Accuracy:", accuracy)


# Save complete pipeline
model_path.parent.mkdir(parents=True, exist_ok=True)

joblib.dump(final_pipeline, model_path)

print("Pipeline Saved Successfully!")
print("Model Location:", model_path)
