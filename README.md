# Huntington's Disease Stage Prediction System

## 1. Problem Statement

The objective of this project is to develop a Machine Learning-based system to predict the stage of Huntington's Disease using patient-related clinical, demographic, and genetic features.

The target variable, `Disease_Stage`, contains four classes:

- Pre-Symptomatic
- Early
- Middle
- Late

## 2. Approach

The project was completed using the following methodology:

### Data Preparation and Exploratory Data Analysis
- Loaded and explored the Huntington's Disease dataset.
- Performed data cleaning and handled missing values.
- Conducted exploratory data analysis.
- Identified numerical, nominal, and ordinal features.

### Data Preprocessing
- Applied One-Hot Encoding to nominal features.
- Applied ordinal encoding to ordinal features.
- Applied Standard Scaling to numerical features.
- Split the dataset into training and testing sets using stratified sampling.

### Model Building and Evaluation
The following Machine Learning algorithms were evaluated:

- Logistic Regression
- Decision Tree
- Random Forest
- Support Vector Machine (SVM)
- Naive Bayes

### Feature Selection and Hyperparameter Tuning
- Applied Recursive Feature Elimination (RFE).
- Performed hyperparameter tuning using GridSearchCV and RandomizedSearchCV.
- Selected the tuned Random Forest model as the final model.

### Model Deployment
- Combined preprocessing, feature selection, and the final model into an end-to-end ML pipeline.
- Serialized the pipeline using Joblib.
- Developed a frontend application using Streamlit.
- Tested the application through local deployment.

## 3. Results

The final Random Forest model achieved the following test results:

| Evaluation Metric | Score |
|---|---:|
| Accuracy | 24.90% |
| Weighted Precision | 24.89% |
| Weighted Recall | 24.90% |
| Weighted F1 Score | 24.89% |

**Important Observation:**

The model achieved approximately 24.90% test accuracy, which was slightly below the Dummy Classifier baseline accuracy of 25.32%.

Therefore, the model does not demonstrate meaningful predictive improvement. Its predictions are experimental and should not be considered clinically reliable.

## 4. Project Structure

```text
Huntington_Disease_Project/
│
├── app/
│   └── app.py
│
├── data/
│   └── Huntington_Disease_Dataset.csv
│
├── models/
│   └── huntington_disease_pipeline.joblib
│
├── notebooks/
│   └── Huntington_Disease_Stage_Prediction.ipynb
│
├── src/
│   ├── preprocessing.py
│   ├── train.py
│   └── predict.py
│
├── requirements.txt
└── README.md
```

## 5. How to Run the Project

### Step 1: Install Dependencies

Open the terminal in the project root directory and execute:

```bash
python -m pip install -r requirements.txt
```

### Step 2: Run the Streamlit Application

Execute the following command:

```bash
python -m streamlit run app/app.py
```

### Step 3: Access the Application

Open the following URL in a web browser:

```text
http://localhost:8501
```

Enter the required patient information and click the **Predict Disease Stage** button to view the experimental prediction.

## 6. Technologies Used

- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn
- Joblib
- Streamlit
- Jupyter Notebook

## 7. Disclaimer

This project is developed for academic and educational purposes only. It is not a medical diagnostic system. The model's current predictive performance is limited, and its outputs must not be used for clinical decisions.