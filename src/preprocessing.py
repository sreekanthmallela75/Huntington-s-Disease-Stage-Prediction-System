
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler


# Nominal categorical features
nominal_cols = [
    "Sex",
    "Family_History",
    "Gene_Mutation_Type",
    "Gene_Factor",
    "Chromosome_Location",
    "Function",
    "Effect",
    "Category"
]


# Ordinal categorical features
ordinal_cols = [
    "Motor_Symptoms",
    "Cognitive_Decline"
]


# Numerical features
numeric_cols = [
    "Age",
    "HTT_CAG_Repeat_Length",
    "Chorea_Score",
    "Brain_Volume_Loss",
    "Functional_Capacity",
    "HTT_Gene_Expression_Level",
    "Protein_Aggregation_Level"
]


def create_preprocessor():

    # Nominal preprocessing
    nominal_pipeline = Pipeline([
        ("onehot", OneHotEncoder(
            drop="first",
            handle_unknown="ignore"
        ))
    ])

    # Ordinal preprocessing
    ordinal_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("ordinal", OrdinalEncoder(
            categories=[
                ["Mild", "Moderate", "Severe"],
                ["Mild", "Moderate", "Severe"]
            ]
        ))
    ])

    # Numerical preprocessing
    numeric_pipeline = Pipeline([
        ("scaler", StandardScaler())
    ])

    # Combine preprocessing
    preprocessor = ColumnTransformer([
        ("nominal", nominal_pipeline, nominal_cols),
        ("ordinal", ordinal_pipeline, ordinal_cols),
        ("numeric", numeric_pipeline, numeric_cols)
    ])

    return preprocessor
