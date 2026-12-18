# Diabetes & Heart Disease Prediction System

An AI-powered web application that predicts the risk of **Diabetes** and **Heart Disease** using Machine Learning. The application allows users to enter medical information and receive predictions through a simple and interactive Streamlit interface.

## Project Overview

This project uses Machine Learning algorithms to analyze medical attributes and predict whether a person may be at risk of diabetes or heart disease.

The main goal is to demonstrate how Machine Learning can be integrated into a web application to support preliminary health risk assessment.

## Features

- **Diabetes Prediction:** Predicts diabetes risk using patient health information.
- **Heart Disease Prediction:** Predicts heart disease risk using relevant medical attributes.
- **Interactive Interface:** User-friendly interface developed with Streamlit.
- **Machine Learning Models:** Uses trained Random Forest models for predictions.
- **Data Preprocessing:** Handles missing values and prepares datasets for model training.
- **Instant Results:** Displays prediction results through the web application.

## Technologies Used

- Python
- Machine Learning
- Scikit-learn
- Pandas
- NumPy
- Streamlit
- Matplotlib
- Seaborn
- HTML/CSS (custom styling)

## Machine Learning Models

The project uses the Random Forest algorithm for both prediction tasks.

| Prediction Task | Algorithm |
|---|---|
| Diabetes Prediction | Random Forest Classifier |
| Heart Disease Prediction | Random Forest Classifier |

## Project Structure

```text
diabetes-heart-disease-prediction/
│
├── app.py
├── style.css
├── requirements.txt
├── README.md
│
├── .streamlit/
│
├── datasets/
│   ├── diabetes.csv
│   └── heart_disease_uci.csv
│
├── notebooks/
│   ├── 01_diabetes_analysis.ipynb
│   └── heart_disease_analysis.ipynb
│
└── models/
    ├── diabetes_model.pkl
    └── heart_model.pkl
```

*Note: The structure above represents the intended project organization. Adjust it to match the actual files in your repository.*

## Installation and Setup

### 1. Clone the Repository

```bash
git clone https://github.com/aqilhayat-dev/diabetes-heart-disease-prediction.git
```

### 2. Navigate to the Project Directory

```bash
cd diabetes-heart-disease-prediction
```

### 3. Create a Virtual Environment (Optional)

```bash
python -m venv venv
```

Activate it on Windows:

```bash
venv\Scripts\activate
```

### 4. Install Dependencies

```bash
pip install -r requirements.txt
```

### 5. Run
