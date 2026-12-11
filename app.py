
import streamlit as st
import pandas as pd
import joblib
from pathlib import Path

# Load the complete ML pipeline
model_path = Path(__file__).parent.parent / "models" / "huntington_disease_pipeline.joblib"
model = joblib.load(model_path)

# Target class mapping
stage_mapping = {
    0: "Pre-Symptomatic",
    1: "Early",
    2: "Middle",
    3: "Late"
}

# Application title
st.title("Huntington's Disease Stage Prediction")
st.write(
    "Enter the details below to generate an experimental prediction."
)

st.header("Patient Information")

with st.form("prediction_form"):

    # Basic Information
    st.subheader("Basic Information")

    age = st.number_input(
        "Age",
        min_value=30.0,
        max_value=80.0,
        value=55.0
    )

    sex = st.selectbox("Sex", ["Female", "Male"])

    family_history = st.selectbox(
        "Family History",
        ["No", "Yes"]
    )

    # Clinical Information
    st.subheader("Clinical Information")

    cag_repeat = st.number_input(
        "HTT CAG Repeat Length",
        min_value=35.0,
        max_value=80.0,
        value=58.0
    )

    motor_symptoms = st.selectbox(
        "Motor Symptoms",
        ["Mild", "Moderate", "Severe"]
    )

    cognitive_decline = st.selectbox(
        "Cognitive Decline",
        ["Mild", "Moderate", "Severe"]
    )

    chorea_score = st.number_input(
        "Chorea Score",
        min_value=0.0,
        max_value=10.0,
        value=4.965
    )

    brain_volume_loss = st.number_input(
        "Brain Volume Loss",
        min_value=2.0,
        max_value=8.5,
        value=5.280
    )

    functional_capacity = st.number_input(
        "Functional Capacity",
        min_value=0.0,
        max_value=100.0,
        value=51.0
    )

    # Genetic Information
    st.subheader("Genetic Information")

    gene_mutation_type = st.selectbox(
        "Gene Mutation Type",
        ["Deletion", "Duplication", "Insertion", "Point Mutation"]
    )

    htt_expression = st.number_input(
        "HTT Gene Expression Level",
        min_value=0.1,
        max_value=2.5,
        value=1.3
    )

    protein_aggregation = st.number_input(
        "Protein Aggregation Level",
        min_value=0.1,
        max_value=5.0,
        value=2.54
    )

    gene_factor = st.selectbox(
        "Gene Factor",
        ["HTT", "HTT (Somatic Expansion)", "MLH1", "MSH3"]
    )

    chromosome_location = st.selectbox(
        "Chromosome Location",
        ["3p22.2", "4p16.3", "5q14.1"]
    )

    function = st.selectbox(
        "Function",
        [
            "CAG Repeat Instability",
            "CAG Trinucleotide Repeat Expansion",
            "Mismatch Repair"
        ]
    )

    effect = st.selectbox(
        "Effect",
        [
            "CAG Repeat Expansion",
            "Faster Disease Onset",
            "Neurodegeneration"
        ]
    )

    category = st.selectbox(
        "Category",
        [
            "Cis-acting Modifier",
            "Primary Cause",
            "Trans-acting Modifier"
        ]
    )

    # Submit button at the bottom of the form
    submitted = st.form_submit_button("Predict Disease Stage")


# Prediction Logic
if submitted:

    input_data = pd.DataFrame([{
        "Age": age,
        "Sex": sex,
        "Family_History": family_history,
        "HTT_CAG_Repeat_Length": cag_repeat,
        "Motor_Symptoms": motor_symptoms,
        "Cognitive_Decline": cognitive_decline,
        "Chorea_Score": chorea_score,
        "Brain_Volume_Loss": brain_volume_loss,
        "Functional_Capacity": functional_capacity,
        "Gene_Mutation_Type": gene_mutation_type,
        "HTT_Gene_Expression_Level": htt_expression,
        "Protein_Aggregation_Level": protein_aggregation,
        "Gene_Factor": gene_factor,
        "Chromosome_Location": chromosome_location,
        "Function": function,
        "Effect": effect,
        "Category": category
    }])

    prediction = model.predict(input_data)[0]
    predicted_stage = stage_mapping[prediction]

    st.subheader("Prediction Result")
    st.success(f"Predicted Disease Stage: {predicted_stage}")

    st.warning(
        "The prediction is based on the input parameters and the model's learned patterns. Results may vary, and the model's test accuracy is approximately 24.90%. Please interpret the predictions."
    )
