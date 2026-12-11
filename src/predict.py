import pandas as pd
import joblib
from pathlib import Path

# Project paths
project_root = Path(__file__).resolve().parent.parent

model_path = project_root / "models" / "huntington_disease_pipeline.joblib"

# Load trained model
model = joblib.load(model_path)

# Target mapping
stage_mapping = {
    0: "Pre-Symptomatic",
    1: "Early",
    2: "Middle",
    3: "Late"
}


def predict_stage(input_data):

    # Convert input data into DataFrame
    input_df = pd.DataFrame([input_data])

    # Predict disease stage
    prediction = model.predict(input_df)

    # Convert predicted value into stage name
    predicted_stage = stage_mapping[int(prediction[0])]

    return predicted_stage
