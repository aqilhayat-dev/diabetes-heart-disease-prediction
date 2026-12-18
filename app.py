"""
HealthPredict AI
================
A Streamlit app that uses two ALREADY TRAINED Random Forest pipelines
(diabetes and heart disease) to make educational risk estimates.

Pages
-----
1. Dashboard
2. Diabetes Prediction
3. Heart Disease Prediction
4. Health Report Analysis (PDF upload -> extract values -> edit -> predict)
5. About Project

Nothing is retrained here. The saved pipelines are loaded with joblib and
receive a one-row DataFrame that uses the exact feature names from training.

Run with:   streamlit run app.py
"""

import html as html_lib
import re
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pymupdf  # PyMuPDF
import streamlit as st

# =====================================================================
# 1. SETTINGS AND CONSTANTS
# =====================================================================

# Paths are built from the location of app.py, so the app works from any folder
BASE_DIR = Path(__file__).resolve().parent
MODELS_DIR = BASE_DIR / "models"
CSS_FILE = BASE_DIR / "style.css"

DIABETES_MODEL_FILE = "diabetes_random_forest.pkl"
HEART_MODEL_FILE = "heart_disease_random_forest.pkl"

PAGES = [
    "Dashboard",
    "Diabetes Prediction",
    "Heart Disease Prediction",
    "Health Report Analysis",
    "About Project",
]

DISCLAIMER = (
    "HealthPredict AI is an educational university project. Its results are "
    "statistical estimates from a machine learning model, <b>not a medical "
    "diagnosis</b>. Please consult a qualified healthcare professional about "
    "any health concern."
)

# Real test-set results of the two saved Random Forest models
# (accuracy is overall; precision / recall / F1 are for class 1)
MODEL_RESULTS = {
    "diabetes": {"name": "Diabetes Random Forest", "accuracy": 76.62, "precision": 70, "recall": 59, "f1": 64},
    "heart": {"name": "Heart Disease Random Forest", "accuracy": 79.89, "precision": 78, "recall": 88, "f1": 83},
}

# Inline SVG icons (Lucide-style line icons)
ICON_PATHS = {
    "home": '<path d="M3 9.5 12 3l9 6.5V20a1 1 0 0 1-1 1h-5v-6H9v6H4a1 1 0 0 1-1-1z"/>',
    "drop": '<path d="M12 2.7S5 10 5 14.5a7 7 0 0 0 14 0C19 10 12 2.7 12 2.7z"/>',
    "heart": '<path d="M20.8 4.6a5.5 5.5 0 0 0-7.8 0L12 5.7l-1-1.1a5.5 5.5 0 0 0-7.8 7.8l1 1.1L12 21l7.8-7.5 1-1.1a5.5 5.5 0 0 0 0-7.8z"/>',
    "file": '<path d="M14 2H6a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V8z"/><path d="M14 2v6h6"/><path d="M8 13h8M8 17h5"/>',
    "info": '<circle cx="12" cy="12" r="10"/><path d="M12 16v-4M12 8h.01"/>',
    "shield": '<path d="M12 22s8-4 8-10V5l-8-3-8 3v7c0 6 8 10 8 10z"/>',
    "cpu": '<rect x="4" y="4" width="16" height="16" rx="2"/><rect x="9" y="9" width="6" height="6"/><path d="M9 1v3M15 1v3M9 20v3M15 20v3M20 9h3M20 14h3M1 9h3M1 14h3"/>',
    "chart": '<path d="M3 3v18h18"/><path d="M7 15l4-4 3 3 5-6"/>',
    "upload": '<path d="M21 15v4a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2v-4"/><path d="M17 8l-5-5-5 5M12 3v12"/>',
    "activity": '<path d="M22 12h-4l-3 9L9 3l-3 9H2"/>',
    "lock": '<rect x="3" y="11" width="18" height="11" rx="2"/><path d="M7 11V7a5 5 0 0 1 10 0v4"/>',
    "database": '<ellipse cx="12" cy="5" rx="9" ry="3"/><path d="M3 5v14c0 1.7 4 3 9 3s9-1.3 9-3V5"/><path d="M3 12c0 1.7 4 3 9 3s9-1.3 9-3"/>',
    "layers": '<path d="M12 2 2 7l10 5 10-5z"/><path d="M2 17l10 5 10-5"/><path d="M2 12l10 5 10-5"/>',
    "check": '<path d="M20 6 9 17l-5-5"/>',
}


def icon(name, size=24):
    """Return an inline SVG icon that inherits the surrounding colour."""
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{size}" height="{size}" viewBox="0 0 24 24" '
        f'fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" '
        f'stroke-linejoin="round">{ICON_PATHS[name]}</svg>'
    )


# =====================================================================
# 2. FORM FIELD DEFINITIONS
# =====================================================================
# Each field says how its input widget should look. For "choice" fields,
# "options" maps the text shown to the user -> the exact ORIGINAL value that
# the saved model saw during training.

DIABETES_FEATURES = [
    "Pregnancies", "Glucose", "BloodPressure", "SkinThickness",
    "Insulin", "BMI", "DiabetesPedigreeFunction", "Age",
]

# In the training data a 0 in these columns means "not measured"
DIABETES_ZERO_MEANS_MISSING = ["Glucose", "BloodPressure", "SkinThickness", "Insulin", "BMI"]

DIABETES_FIELDS = {
    "Pregnancies": {"label": "Pregnancies", "kind": "int", "min": 0, "max": 25, "default": 1,
                    "help": "Number of times pregnant (0 if none)."},
    "Glucose": {"label": "Glucose (mg/dL)", "kind": "int", "min": 0, "max": 600, "default": 117,
                "help": "Plasma glucose concentration. Enter 0 if unknown - it is treated as missing, exactly as in training."},
    "BloodPressure": {"label": "Blood pressure - diastolic (mm Hg)", "kind": "int", "min": 0, "max": 250, "default": 72,
                      "help": "Diastolic blood pressure (the lower number). Enter 0 if unknown."},
    "SkinThickness": {"label": "Skin thickness (mm)", "kind": "int", "min": 0, "max": 120, "default": 23,
                      "help": "Triceps skin fold thickness. Enter 0 if unknown."},
    "Insulin": {"label": "Insulin (mu U/ml)", "kind": "int", "min": 0, "max": 1000, "default": 30,
                "help": "2-hour serum insulin. Enter 0 if unknown."},
    "BMI": {"label": "BMI (kg/m²)", "kind": "float", "min": 0.0, "max": 80.0, "default": 32.0, "step": 0.1, "format": "%.1f",
            "help": "Body mass index. Enter 0 if unknown."},
    "DiabetesPedigreeFunction": {"label": "Diabetes pedigree function", "kind": "float", "min": 0.0, "max": 3.0,
                                 "default": 0.372, "step": 0.001, "format": "%.3f",
                                 "help": "A score describing diabetes family history (dataset range is about 0.08 to 2.42)."},
    "Age": {"label": "Age (years)", "kind": "int", "min": 1, "max": 120, "default": 29,
            "help": "The training data contains ages 21 to 81."},
}

DIABETES_GROUPS = [
    ("Patient profile", ["Age", "Pregnancies", "DiabetesPedigreeFunction"]),
    ("Blood tests", ["Glucose", "Insulin"]),
    ("Body measurements", ["BloodPressure", "SkinThickness", "BMI"]),
]

HEART_FEATURES = ["age", "sex", "cp", "trestbps", "chol", "fbs", "restecg", "thalch", "exang", "oldpeak", "slope"]

# In the training data a 0 in these columns was treated as a missing value
HEART_ZERO_MEANS_MISSING = ["trestbps", "chol"]

HEART_FIELDS = {
    "age": {"label": "Age (years)", "kind": "int", "min": 1, "max": 120, "default": 54,
            "help": "The training data contains ages 28 to 77."},
    "sex": {"label": "Sex", "kind": "choice", "default": "Male",
            "options": {"Male": "Male", "Female": "Female"}},
    "cp": {"label": "Chest pain type", "kind": "choice", "default": "Asymptomatic",
           "options": {"Typical angina": "typical angina", "Atypical angina": "atypical angina",
                       "Non-anginal pain": "non-anginal", "Asymptomatic": "asymptomatic"}},
    "trestbps": {"label": "Resting blood pressure (mm Hg)", "kind": "int", "min": 0, "max": 300, "default": 130,
                 "help": "Resting systolic blood pressure (the upper number). Enter 0 if unknown - treated as missing, as in training."},
    "chol": {"label": "Serum cholesterol (mg/dL)", "kind": "int", "min": 0, "max": 800, "default": 240,
             "help": "Total cholesterol. Enter 0 if unknown - treated as missing, as in training."},
    "thalch": {"label": "Maximum heart rate achieved (bpm)", "kind": "int", "min": 40, "max": 250, "default": 150,
               "help": "Highest heart rate reached during exercise testing."},
    "oldpeak": {"label": "ST depression (oldpeak)", "kind": "float", "min": -3.0, "max": 8.0, "default": 1.0,
                "step": 0.1, "format": "%.1f", "help": "ST depression induced by exercise relative to rest."},
    "fbs": {"label": "Fasting blood sugar > 120 mg/dL", "kind": "choice", "default": "No (120 or below)",
            "options": {"No (120 or below)": False, "Yes (above 120)": True}},
    "restecg": {"label": "Resting ECG result", "kind": "choice", "default": "Normal",
                "options": {"Normal": "normal", "ST-T wave abnormality": "st-t abnormality",
                            "Left ventricular hypertrophy": "lv hypertrophy"}},
    "exang": {"label": "Exercise-induced angina", "kind": "choice", "default": "No",
              "options": {"No": False, "Yes": True}},
    "slope": {"label": "Slope of peak exercise ST segment", "kind": "choice", "default": "Flat",
              "options": {"Upsloping": "upsloping", "Flat": "flat", "Downsloping": "downsloping"}},
}

HEART_GROUPS = [
    ("Patient profile", ["age", "sex"]),
    ("Cardiac measurements", ["trestbps", "chol", "thalch", "oldpeak"]),
    ("Clinical indicators", ["cp", "fbs", "restecg", "exang", "slope"]),
]

# Wording used in result cards
DISEASE_TEXT = {
    "diabetes": {
        "name": "Diabetes",
        "class0": "No diabetes",
        "class1": "Diabetes",
        "positive_title": "Diabetes pattern detected",
        "negative_title": "No diabetes pattern detected",
    },
    "heart": {
        "name": "Heart disease",
        "class0": "No heart disease",
        "class1": "Heart disease",
        "positive_title": "Heart disease pattern detected",
        "negative_title": "No heart disease pattern detected",
    },
}


# =====================================================================
# 3. SMALL HELPER FUNCTIONS (HTML, CSS, NAVIGATION)
# =====================================================================

def show_html(markup):
    """Show an HTML snippet. Leading spaces are removed so Markdown never treats it as code."""
    cleaned = "\n".join(line.strip() for line in markup.strip().splitlines() if line.strip())
    st.markdown(cleaned.replace("$", "&#36;"), unsafe_allow_html=True)


def load_css():
    """Inject style.css into the page."""
    if CSS_FILE.exists():
        st.markdown(f"<style>{CSS_FILE.read_text(encoding='utf-8')}</style>", unsafe_allow_html=True)
    else:
        st.warning("style.css was not found next to app.py, so the default Streamlit look is being used.")


def go_to(page_name):
    """Button callback: switch the sidebar navigation to another page."""
    st.session_state["page"] = page_name


def page_header(title, subtitle, icon_name):
    show_html(f"""
        <div class="hp-page-header">
            <div class="hp-page-icon">{icon(icon_name)}</div>
            <div>
                <div class="hp-page-title">{title}</div>
                <p class="hp-page-sub">{subtitle}</p>
            </div>
        </div>
    """)


def section_title(text):
    show_html(f'<div class="hp-section-title">{text}</div>')


def group_title(text):
    show_html(f'<div class="hp-group-title">{text}</div>')


def note_box(text):
    show_html(f'<div class="hp-note">{icon("info", 20)}<div>{text}</div></div>')


def disclaimer_box():
    show_html(f'<div class="hp-disclaimer"><b>Medical disclaimer.</b> {DISCLAIMER}</div>')


def format_percent(value):
    """76.62 -> '76.62%'   70 -> '70%'"""
    return f"{value:g}%"


# =====================================================================
# 4. MODEL LOADING AND PREDICTION
# =====================================================================

@st.cache_resource(show_spinner=False)
def load_model(file_name):
    """Load a saved pipeline with joblib. Returns (model, error_message)."""
    model_path = MODELS_DIR / file_name
    if not model_path.exists():
        return None, f"Model file not found: {model_path}. Place the .pkl file inside the 'models' folder."
    try:
        return joblib.load(model_path), None
    except Exception as error:  # a broken or incompatible file
        return None, (
            f"The model file {file_name} could not be loaded ({error}). "
            "Install the package versions listed in requirements.txt."
        )


def show_model_error(message):
    st.error(message)


def default_values(fields):
    """The starting value of every field in a form."""
    return {name: field["default"] for name, field in fields.items()}


def validate_inputs(fields, selected):
    """Return a list of error messages (empty list means everything is valid)."""
    errors = []
    for name, field in fields.items():
        value = selected.get(name)
        if value is None:
            errors.append(f"<b>{field['label']}</b> is required.")
        elif field["kind"] != "choice" and not (field["min"] <= value <= field["max"]):
            errors.append(f"<b>{field['label']}</b> must be between {field['min']} and {field['max']}.")
    return errors


def build_diabetes_dataframe(model, selected):
    """One-row DataFrame with the exact feature names/order the model was trained on."""
    row = {name: float(selected[name]) for name in DIABETES_FEATURES}
    data = pd.DataFrame([row], columns=DIABETES_FEATURES)
    # Same cleaning as training: a 0 in these columns means "not measured"
    data[DIABETES_ZERO_MEANS_MISSING] = data[DIABETES_ZERO_MEANS_MISSING].replace(0, np.nan)
    # Use the order stored inside the model, if available
    if hasattr(model, "feature_names_in_"):
        data = data[list(model.feature_names_in_)]
    return data


def build_heart_dataframe(model, selected):
    """One-row DataFrame with ORIGINAL (raw) values. The saved pipeline encodes them itself."""
    row = {}
    for name in HEART_FEATURES:
        field = HEART_FIELDS[name]
        if field["kind"] == "choice":
            row[name] = field["options"][selected[name]]  # exact value used in training
        else:
            row[name] = float(selected[name])
    data = pd.DataFrame([row], columns=HEART_FEATURES)
    # Same cleaning as training: 0 blood pressure / cholesterol means "not measured"
    data[HEART_ZERO_MEANS_MISSING] = data[HEART_ZERO_MEANS_MISSING].replace(0, np.nan)
    if hasattr(model, "feature_names_in_"):
        data = data[list(model.feature_names_in_)]
    return data


def run_model(model, input_data):
    """Predict the class and (when supported) the class probabilities."""
    predicted_class = int(model.predict(input_data)[0])
    probabilities = None
    if hasattr(model, "predict_proba"):
        probability_values = model.predict_proba(input_data)[0]
        probabilities = {int(c): float(p) for c, p in zip(model.classes_, probability_values)}
    return {"predicted_class": predicted_class, "probabilities": probabilities, "input_data": input_data}


def make_prediction(disease, selected):
    """Validate-free prediction helper. Returns (result, error_message)."""
    model_file = DIABETES_MODEL_FILE if disease == "diabetes" else HEART_MODEL_FILE
    model, error = load_model(model_file)
    if error:
        return None, error
    try:
        if disease == "diabetes":
            input_data = build_diabetes_dataframe(model, selected)
        else:
            input_data = build_heart_dataframe(model, selected)
        result = run_model(model, input_data)
        result["disease"] = disease
        return result, None
    except Exception as prediction_error:
        return None, f"The model could not make a prediction: {prediction_error}"


def show_validation_errors(errors):
    items = "".join(f"<li>{message}</li>" for message in errors)
    st.markdown(f"**Please fix the following before predicting:**<ul>{items}</ul>", unsafe_allow_html=True)


# =====================================================================
# 5. RESULT CARD
# =====================================================================

def render_result_card(result):
    """Professional result card with a probability gauge and the educational disclaimer."""
    text = DISEASE_TEXT[result["disease"]]
    predicted_class = result["predicted_class"]
    is_positive = predicted_class == 1
    title = text["positive_title"] if is_positive else text["negative_title"]
    class_name = text["class1"] if is_positive else text["class0"]
    probabilities = result["probabilities"]

    if probabilities is not None:
        probability_class1 = probabilities.get(1, 0.0) * 100
        gauge_html = f"""
            <div class="hp-gauge" style="--pct:{probability_class1:.1f}">
                <div class="hp-gauge-inner"><b>{probability_class1:.1f}%</b><small>probability of class 1</small></div>
            </div>"""
        bars_html = f"""
            <div class="hp-result-bars">
                <div class="hp-bar-row">
                    <div class="hp-bar-label"><span>Class 0 - {text['class0']}</span><b>{probabilities.get(0, 0.0) * 100:.1f}%</b></div>
                    <div class="hp-bar"><span style="--w:{probabilities.get(0, 0.0) * 100:.1f}%"></span></div>
                </div>
                <div class="hp-bar-row">
                    <div class="hp-bar-label"><span>Class 1 - {text['class1']}</span><b>{probability_class1:.1f}%</b></div>
                    <div class="hp-bar rose"><span style="--w:{probability_class1:.1f}%"></span></div>
                </div>
            </div>"""
    else:
        gauge_html = ""
        bars_html = ""

    show_html(f"""
        <div class="hp-result {'positive' if is_positive else ''}">
            <div class="hp-result-label">Model prediction</div>
            <div class="hp-result-main">
                {gauge_html}
                <div class="hp-result-text">
                    <span class="hp-class-pill">Predicted class: {predicted_class} - {class_name}</span>
                    <h3>{title}</h3>
                    <p>This is the output of the saved Random Forest model for the values you entered.
                    It describes a statistical pattern, not your health status.</p>
                </div>
            </div>
            {bars_html}
            <div class="hp-result-note">{icon("shield", 18)}<div>
                <b>Educational estimate only.</b> This result is not a confirmed diagnosis and has not been
                clinically validated. Please consult a qualified healthcare professional for any health concern.
            </div></div>
        </div>
    """)

    with st.expander("See the exact data sent to the model"):
        st.caption("Empty cells (NaN) are values that were entered as 0, which the model's own imputer fills in.")
        st.dataframe(result["input_data"])


# =====================================================================
# 6. FORM WIDGETS (shared by the prediction pages and the report page)
# =====================================================================

def render_field(field, key, initial, hint=""):
    """Draw one input widget (number box or dropdown) and return its value."""
    label = field["label"] + (f"  ·  {hint}" if hint else "")
    help_text = field.get("help")

    if field["kind"] == "choice":
        choices = list(field["options"].keys())
        index = choices.index(initial) if initial in choices else None
        return st.selectbox(label, choices, index=index, key=key, help=help_text,
                            placeholder="Select an option")

    if field["kind"] == "int":
        value = None if initial is None else int(round(initial))
        return st.number_input(label, min_value=int(field["min"]), max_value=int(field["max"]),
                               value=value, step=1, key=key, help=help_text, placeholder="Enter a value")

    value = None if initial is None else float(initial)
    return st.number_input(label, min_value=float(field["min"]), max_value=float(field["max"]),
                           value=value, step=float(field.get("step", 0.1)),
                           format=field.get("format", "%.2f"), key=key, help=help_text,
                           placeholder="Enter a value")


def render_form_groups(fields, groups, key_prefix, initial_values, hints=None):
    """Lay the fields out in one column per group. Returns {field name: value}."""
    hints = hints or {}
    selected = {}
    columns = st.columns(len(groups))
    for column, (title, field_names) in zip(columns, groups):
        with column:
            group_title(title)
            for name in field_names:
                selected[name] = render_field(fields[name], f"{key_prefix}_{name}",
                                              initial_values.get(name), hints.get(name, ""))
    return selected


# =====================================================================
# 7. PDF TEXT EXTRACTION
# =====================================================================
# The extraction uses simple text patterns (regular expressions). It is
# deliberately cautious: a value is only filled in when it was found in the
# text AND is in a plausible range. Nothing is ever guessed.

# Number measurements: label patterns, plausible range and optional mmol/L factor
NUMBER_SPECS = {
    "age": {"title": "Age", "unit": "years", "labels": [r"\bage\b\s*(?:/\s*(?:sex|gender))?"],
            "min": 1, "max": 120, "gap": 12},
    "pregnancies": {"title": "Pregnancies", "unit": "", "labels": [r"pregnanc(?:y|ies)", r"\bgravida\b"],
                    "min": 0, "max": 25, "gap": 12},
    "glucose": {"title": "Glucose", "unit": "mg/dL",
                "labels": [r"glucose", r"blood\s*sugar", r"\bFBS\b", r"\bFBG\b", r"\bRBS\b"],
                "exclude_before": r"urine|hba1c|a1c|average|estimated|eag",
                "min": 20, "max": 600, "mmol_factor": 18.016, "gap": 40},
    "insulin": {"title": "Insulin", "unit": "mu U/ml", "labels": [r"insulin"],
                "exclude_before": r"anti|proinsulin", "min": 1, "max": 1000, "gap": 30},
    "skin_thickness": {"title": "Skin thickness", "unit": "mm",
                       "labels": [r"skin\s*-?\s*fold(?:\s*thickness)?", r"skin\s*thickness", r"triceps\s*(?:skin\s*-?\s*fold)?"],
                       "min": 1, "max": 120, "gap": 25},
    "bmi": {"title": "BMI", "unit": "kg/m²", "labels": [r"\bBMI\b", r"body\s*mass\s*index"],
            "min": 8, "max": 80, "gap": 25},
    "cholesterol": {"title": "Total cholesterol", "unit": "mg/dL",
                    "labels": [r"(?:total\s*)?cholesterol(?:\s*,?\s*total)?"],
                    "exclude_before": r"hdl|ldl|vldl|non[\s-]*hdl",
                    "exclude_inside": r"hdl|ldl|ratio",
                    "min": 50, "max": 700, "mmol_factor": 38.67, "gap": 40},
    "max_heart_rate": {"title": "Maximum heart rate", "unit": "bpm",
                       "labels": [r"max(?:imum)?\.?\s*heart\s*rate", r"peak\s*heart\s*rate", r"\bthalach?\b"],
                       "min": 40, "max": 250, "gap": 25},
    "oldpeak": {"title": "ST depression (oldpeak)", "unit": "", "labels": [r"\boldpeak\b", r"st\s*depression"],
                "min": -3, "max": 8, "gap": 25},
}

# Which row in the results table each extracted value belongs to
RESULT_ROWS = [
    ("age", "Age", "years"),
    ("sex", "Sex", ""),
    ("pregnancies", "Pregnancies", ""),
    ("glucose", "Glucose", "mg/dL"),
    ("bp_systolic", "Blood pressure - systolic", "mm Hg"),
    ("bp_diastolic", "Blood pressure - diastolic", "mm Hg"),
    ("insulin", "Insulin", "mu U/ml"),
    ("skin_thickness", "Skin thickness", "mm"),
    ("bmi", "BMI", "kg/m²"),
    ("cholesterol", "Total cholesterol", "mg/dL"),
    ("max_heart_rate", "Maximum heart rate", "bpm"),
    ("oldpeak", "ST depression (oldpeak)", ""),
    ("cp", "Chest pain type", ""),
    ("fbs", "Fasting blood sugar > 120", ""),
    ("restecg", "Resting ECG", ""),
    ("exang", "Exercise-induced angina", ""),
    ("slope", "ST segment slope", ""),
]

# Link between extracted values and the model's input fields
DIABETES_SOURCES = {"Pregnancies": "pregnancies", "Glucose": "glucose", "BloodPressure": "bp_diastolic",
                    "SkinThickness": "skin_thickness", "Insulin": "insulin", "BMI": "bmi", "Age": "age"}
HEART_SOURCES = {"age": "age", "sex": "sex", "cp": "cp", "trestbps": "bp_systolic", "chol": "cholesterol",
                 "fbs": "fbs", "restecg": "restecg", "thalch": "max_heart_rate", "exang": "exang",
                 "oldpeak": "oldpeak", "slope": "slope"}


def empty_result(note=""):
    return {"value": None, "snippet": "", "note": note}


def shorten(text, limit=90):
    """Collapse whitespace so the matched text fits in one table cell."""
    text = re.sub(r"\s+", " ", text).strip()
    return text if len(text) <= limit else text[:limit] + "..."


def find_number(text, spec):
    """Look for 'label ... number' and return the first plausible value."""
    valid, rejected = [], []
    for label in spec["labels"]:
        pattern = label + r"[^\d\-]{0," + str(spec.get("gap", 40)) + r"}?(-?\d+(?:\.\d+)?)\s*(mmol\s*/\s*l)?"
        for match in re.finditer(pattern, text, flags=re.IGNORECASE):
            before = text[max(0, match.start() - 20):match.start()]
            if spec.get("exclude_before") and re.search(spec["exclude_before"], before, re.IGNORECASE):
                continue
            if spec.get("exclude_inside") and re.search(spec["exclude_inside"], match.group(0), re.IGNORECASE):
                continue
            value = float(match.group(1))
            note = ""
            if match.group(2) and spec.get("mmol_factor"):  # the report states mmol/L: convert to mg/dL
                original = value
                value = round(value * spec["mmol_factor"], 1)
                note = f"Converted from {original:g} mmol/L to mg/dL."
            if spec["min"] <= value <= spec["max"]:
                valid.append({"value": value, "snippet": shorten(match.group(0)), "note": note})
            else:
                rejected.append(value)

    if valid:
        chosen = dict(valid[0])
        different = sorted({item["value"] for item in valid})
        if len(different) > 1:
            shown = ", ".join(f"{v:g}" for v in different[:4])
            chosen["note"] = (chosen["note"] + f" Several different values found ({shown}); the first was used.").strip()
        return chosen
    if rejected:
        return empty_result(f"Found {rejected[0]:g}, which is outside the expected range "
                            f"{spec['min']}-{spec['max']} {spec['unit']} - the unit may differ, so it was not used.")
    return empty_result()


def find_blood_pressure(text):
    """Return (systolic_result, diastolic_result). Reads '120/80' or 'Systolic: 120'."""
    pair = re.search(r"(?:blood\s*pressure|\bBP\b)[^\d]{0,25}?(\d{2,3})\s*/\s*(\d{2,3})", text, re.IGNORECASE)
    if pair:
        systolic, diastolic = int(pair.group(1)), int(pair.group(2))
        if 70 <= systolic <= 260 and 40 <= diastolic <= 150 and systolic > diastolic:
            snippet = shorten(pair.group(0))
            return ({"value": float(systolic), "snippet": snippet, "note": ""},
                    {"value": float(diastolic), "snippet": snippet, "note": ""})
        invalid = empty_result(f"Found {systolic}/{diastolic}, which is not a plausible blood pressure - not used.")
        return invalid, dict(invalid)

    systolic = find_number(text, {"labels": [r"systolic(?:\s*(?:bp|blood\s*pressure))?"], "min": 70, "max": 260,
                                  "unit": "mm Hg", "gap": 20})
    diastolic = find_number(text, {"labels": [r"diastolic(?:\s*(?:bp|blood\s*pressure))?"], "min": 40, "max": 150,
                                   "unit": "mm Hg", "gap": 20})
    return systolic, diastolic


def find_choice(text, label_pattern, options, window=40):
    """Find a label, then look for one of the allowed words right after it."""
    for label_match in re.finditer(label_pattern, text, flags=re.IGNORECASE):
        after = text[label_match.end():label_match.end() + window]
        best = None
        for option_pattern, value in options:
            found = re.search(option_pattern, after, flags=re.IGNORECASE)
            if found and (best is None or found.start() < best[0]):
                best = (found.start(), value)
        if best is not None:
            snippet = shorten(text[label_match.start():label_match.end() + window], 70)
            return {"value": best[1], "snippet": snippet, "note": ""}
    return empty_result()


def find_sex(text):
    patterns = [
        r"\b(?:sex|gender)\b\s*[:\-]?\s*(male|female|m|f)\b",
        r"\bage\s*/\s*(?:sex|gender)\s*[:\-]?\s*\d{1,3}\s*(?:years?|yrs?|y)?\s*[/,\-]?\s*(male|female|m|f)\b",
    ]
    for pattern in patterns:
        match = re.search(pattern, text, flags=re.IGNORECASE)
        if match:
            value = "Male" if match.group(1).lower().startswith("m") else "Female"
            return {"value": value, "snippet": shorten(match.group(0)), "note": ""}
    return empty_result()


def extract_measurements(text):
    """Run every extractor and return {key: {value, snippet, note}}."""
    text = text.replace("\u00a0", " ")
    found = {key: find_number(text, spec) for key, spec in NUMBER_SPECS.items()}
    found["bp_systolic"], found["bp_diastolic"] = find_blood_pressure(text)
    found["sex"] = find_sex(text)

    yes_no = [(r"\b(?:true|yes)\b", True), (r"\b(?:false|no)\b", False)]
    found["cp"] = find_choice(text, r"chest\s*pain(?:\s*type)?", [
        (r"atypical\s*angina", "atypical angina"), (r"typical\s*angina", "typical angina"),
        (r"non[\s-]*anginal", "non-anginal"), (r"asymptomatic", "asymptomatic")])
    found["fbs"] = find_choice(text, r"fasting\s*blood\s*sugar\s*(?:>|greater\s*than)\s*120(?:\s*mg/dl)?|\bfbs\s*>\s*120", yes_no)
    found["restecg"] = find_choice(text, r"resting\s*(?:ecg|ekg|electrocardiogra\w*)|\brestecg\b", [
        (r"normal", "normal"), (r"st[\s-]*t(?:\s*wave)?\s*abnormality", "st-t abnormality"),
        (r"(?:lv|left\s*ventricular)\s*hypertrophy", "lv hypertrophy")])
    found["exang"] = find_choice(text, r"exercise[\s-]*induced\s*angina|\bexang\b", yes_no)
    found["slope"] = find_choice(text, r"\bslope\b|peak\s*exercise\s*st\s*segment", [
        (r"upsloping", "upsloping"), (r"flat", "flat"), (r"downsloping", "downsloping")])
    return found


def analyse_pdf(pdf_bytes, file_name):
    """Read a PDF fully in memory (nothing is saved to disk) and extract values."""
    report = {"file_name": file_name, "error": None, "is_scanned": False, "pages": 0,
              "characters": 0, "text_preview": "", "measurements": {}}
    try:
        document = pymupdf.open(stream=pdf_bytes, filetype="pdf")
    except Exception:
        report["error"] = "This file could not be opened as a PDF. It may be damaged or not a real PDF file."
        return report

    try:
        if document.needs_pass:
            report["error"] = "This PDF is password-protected. Please remove the password and upload it again."
            return report
        report["pages"] = document.page_count
        page_texts = [page.get_text() for page in document]
        has_images = any(page.get_images() for page in document)
    except Exception:
        report["error"] = "The PDF was opened but its content could not be read."
        return report
    finally:
        document.close()

    text = "\n".join(page_texts)
    report["characters"] = len(text.strip())
    report["text_preview"] = text.strip()[:4000]

    if report["characters"] < 30:  # almost no selectable text
        report["is_scanned"] = True
        report["has_images"] = has_images
        return report

    report["measurements"] = extract_measurements(text)
    return report


def status_of(item):
    """Return (label, css class) describing how reliable an extracted value is."""
    if item["value"] is not None and not item["note"]:
        return "Found", "ok"
    if item["value"] is not None:
        return "Check", "warn"
    if item["note"]:
        return "Unreliable", "bad"
    return "Not found", "none"


def render_extraction_table(measurements):
    """Organised table of everything that was (or was not) found in the report."""
    rows = ""
    for key, title, unit in RESULT_ROWS:
        item = measurements.get(key, empty_result())
        status_text, status_class = status_of(item)
        if item["value"] is None:
            shown = "-"
        elif isinstance(item["value"], float):
            shown = f"{item['value']:g} {unit}".strip()
        else:
            shown = str(item["value"])
        detail = html_lib.escape(item["snippet"])
        if item["note"]:
            detail += f"<br><i>{html_lib.escape(item['note'])}</i>"
        rows += (f"<tr><td><b>{title}</b></td><td>{html_lib.escape(shown)}</td>"
                 f'<td><span class="hp-badge {status_class}">{status_text}</span></td>'
                 f'<td class="muted">{detail or "-"}</td></tr>')
    show_html(f"""
        <div class="hp-table-wrap"><table class="hp-table">
            <thead><tr><th>Measurement</th><th>Extracted value</th><th>Status</th><th>Matched text / note</th></tr></thead>
            <tbody>{rows}</tbody>
        </table></div>
    """)


def prefill_for_field(field, raw_value):
    """Turn an extracted value into something the form widget accepts (or None)."""
    if raw_value is None:
        return None
    if field["kind"] == "choice":
        for label, model_value in field["options"].items():
            if model_value == raw_value and type(model_value) is type(raw_value):
                return label
        return None
    if field["min"] <= raw_value <= field["max"]:
        return raw_value
    return None


# =====================================================================
# 8. PAGES
# =====================================================================

def render_sidebar():
    with st.sidebar:
        show_html(f"""
            <div class="hp-brand">
                <div class="hp-brand-logo">{icon("activity", 24)}</div>
                <div><div class="hp-brand-name">HealthPredict AI</div><div class="hp-brand-sub">Health risk insights</div></div>
            </div>
            <div class="hp-side-label">Navigation</div>
        """)
        st.radio("Navigation", PAGES, key="page", label_visibility="collapsed")

        diabetes_ok = load_model(DIABETES_MODEL_FILE)[1] is None
        heart_ok = load_model(HEART_MODEL_FILE)[1] is None
        show_html(f"""
            <div class="hp-side-card">
                <div class="hp-side-label" style="margin:0 0 .4rem">Model status</div>
                <div class="hp-status-row"><span class="hp-dot {'ok' if diabetes_ok else 'bad'}"></span>Diabetes model {'ready' if diabetes_ok else 'missing'}</div>
                <div class="hp-status-row"><span class="hp-dot {'ok' if heart_ok else 'bad'}"></span>Heart disease model {'ready' if heart_ok else 'missing'}</div>
            </div>
            <div class="hp-side-card">Educational use only. Results are estimates, not a medical diagnosis.</div>
        """)


def page_dashboard():
    # ----- Welcome section -----
    show_html(f"""
        <div class="hp-hero">
            <svg class="hp-hero-ecg" viewBox="0 0 400 120" fill="none" stroke="#FFFFFF" stroke-width="3" stroke-linecap="round" stroke-linejoin="round">
                <path d="M0 62 H90 L110 62 L128 18 L152 106 L172 40 L188 62 H260 L280 62 L296 30 L316 92 L332 62 H400"/>
            </svg>
            <span class="hp-hero-pill">AI-powered health risk screening · Educational project</span>
            <div class="hp-hero-title">Welcome to <span>HealthPredict AI</span></div>
            <p class="hp-hero-text">Estimate diabetes and heart disease risk patterns with two trained Random Forest
            models. Enter values yourself, or upload a medical report PDF and let the app extract the measurements
            for you to review.</p>
            <div class="hp-hero-stats">
                <div><b>2</b><span>Trained Random Forest models</span></div>
                <div><b>8 + 11</b><span>Model input features</span></div>
                <div><b>PDF</b><span>Report value extraction</span></div>
            </div>
        </div>
    """)

    # ----- Feature cards with navigation buttons -----
    section_title("What would you like to do?")
    card_data = [
        ("drop", "teal", "accent-teal", "Diabetes Prediction",
         "Enter 8 clinical measurements such as glucose, BMI and age to get a diabetes risk estimate.",
         "Diabetes Prediction"),
        ("heart", "rose", "accent-rose", "Heart Disease Prediction",
         "Provide 11 cardiac and clinical indicators to estimate a heart disease risk pattern.",
         "Heart Disease Prediction"),
        ("upload", "cyan", "accent-cyan", "Health Report Upload",
         "Upload a text-based PDF report, review the extracted values, then run a prediction.",
         "Health Report Analysis"),
    ]
    columns = st.columns(3)
    for column, (icon_name, color, accent, title, text, target) in zip(columns, card_data):
        with column:
            show_html(f"""
                <div class="hp-card {accent}">
                    <div class="hp-card-icon {color}">{icon(icon_name)}</div>
                    <h3>{title}</h3><p>{text}</p>
                </div>
            """)
            st.button(f"Open {title}", key=f"open_{target}", on_click=go_to, args=(target,), type="primary")

    # ----- Project highlights -----
    section_title("Project highlights")
    show_html(f"""
        <div class="hp-grid">
            <div class="hp-card"><div class="hp-card-icon teal">{icon("cpu")}</div><h3>Pre-trained pipelines</h3>
                <p>Saved Scikit-learn pipelines include their own imputers and encoders. Nothing is retrained.</p></div>
            <div class="hp-card"><div class="hp-card-icon cyan">{icon("file")}</div><h3>Report analysis</h3>
                <p>PyMuPDF reads text-based PDFs and every extracted value stays editable before prediction.</p></div>
            <div class="hp-card"><div class="hp-card-icon navy">{icon("lock")}</div><h3>Private by design</h3>
                <p>Uploaded reports are processed in memory only and are never saved to disk.</p></div>
            <div class="hp-card"><div class="hp-card-icon amber">{icon("check")}</div><h3>Input validation</h3>
                <p>Required fields, ranges and clear error messages guard every prediction.</p></div>
        </div>
    """)

    # ----- Model performance summary -----
    section_title("Model performance summary")
    show_html('<p style="color:#64748B;margin:-.4rem 0 1rem;font-size:.9rem">Test-set results. Accuracy is overall; precision, recall and F1-score are for class 1.</p>')
    performance_columns = st.columns(2)
    for column, (key, tag, bar_class) in zip(performance_columns, [("diabetes", "Diabetes", ""), ("heart", "Heart disease", "rose")]):
        data = MODEL_RESULTS[key]
        bars = ""
        for label, value in [("Accuracy", data["accuracy"]), ("Precision (class 1)", data["precision"]),
                             ("Recall (class 1)", data["recall"]), ("F1-score (class 1)", data["f1"])]:
            bars += f"""
                <div class="hp-bar-row">
                    <div class="hp-bar-label"><span>{label}</span><b>{format_percent(value)}</b></div>
                    <div class="hp-bar {bar_class}"><span style="--w:{value}%"></span></div>
                </div>"""
        with column:
            show_html(f"""
                <div class="hp-model-card">
                    <div class="hp-model-head"><h3>{data['name']}</h3><span class="hp-tag {bar_class}">{tag}</span></div>
                    {bars}
                </div>
            """)

    # ----- Technology overview -----
    section_title("Technology overview")
    chips = [("Python", "cpu"), ("Streamlit", "layers"), ("Custom CSS", "file"), ("Pandas", "database"),
             ("NumPy", "chart"), ("Scikit-learn", "cpu"), ("Joblib", "database"), ("PyMuPDF", "file")]
    chip_html = "".join(f'<span class="hp-chip">{icon(name, 16)}{label}</span>' for label, name in chips)
    show_html(f'<div class="hp-chips">{chip_html}</div>')

    disclaimer_box()


def page_diabetes():
    page_header("Diabetes Prediction", "Estimate a diabetes risk pattern from 8 clinical measurements.", "drop")
    model, error = load_model(DIABETES_MODEL_FILE)
    if error:
        show_model_error(error)
        return

    note_box("Enter <b>0</b> for any measurement you do not know (glucose, blood pressure, skin thickness, insulin or BMI). "
             "As in training, a 0 is treated as a <b>missing value</b> and filled by the model's own median imputer.")

    initial = st.session_state.get("diabetes_saved_inputs") or default_values(DIABETES_FIELDS)
    with st.form("diabetes_form"):
        selected = render_form_groups(DIABETES_FIELDS, DIABETES_GROUPS, "diabetes", initial)
        submitted = st.form_submit_button("Predict diabetes risk", type="primary")

    if submitted:
        st.session_state["diabetes_saved_inputs"] = selected
        errors = validate_inputs(DIABETES_FIELDS, selected)
        if errors:
            st.session_state.pop("diabetes_result", None)
            show_validation_errors(errors)
        else:
            result, prediction_error = make_prediction("diabetes", selected)
            if prediction_error:
                st.session_state.pop("diabetes_result", None)
                st.error(prediction_error)
            else:
                st.session_state["diabetes_result"] = result

    if st.session_state.get("diabetes_result"):
        render_result_card(st.session_state["diabetes_result"])
    disclaimer_box()


def page_heart():
    page_header("Heart Disease Prediction", "Estimate a heart disease risk pattern from 11 clinical indicators.", "heart")
    model, error = load_model(HEART_MODEL_FILE)
    if error:
        show_model_error(error)
        return

    note_box("The saved pipeline performs its own preprocessing, so the original category values are passed directly. "
             "As in training, a resting blood pressure or cholesterol of <b>0</b> is treated as a missing value.")

    initial = st.session_state.get("heart_saved_inputs") or default_values(HEART_FIELDS)
    with st.form("heart_form"):
        selected = render_form_groups(HEART_FIELDS, HEART_GROUPS, "heart", initial)
        submitted = st.form_submit_button("Predict heart disease risk", type="primary")

    if submitted:
        st.session_state["heart_saved_inputs"] = selected
        errors = validate_inputs(HEART_FIELDS, selected)
        if errors:
            st.session_state.pop("heart_result", None)
            show_validation_errors(errors)
        else:
            result, prediction_error = make_prediction("heart", selected)
            if prediction_error:
                st.session_state.pop("heart_result", None)
                st.error(prediction_error)
            else:
                st.session_state["heart_result"] = result

    if st.session_state.get("heart_result"):
        render_result_card(st.session_state["heart_result"])
    disclaimer_box()


def page_report():
    page_header("Health Report Analysis", "Upload a PDF report, review the extracted values, then run a prediction.", "file")
    note_box("Reports are read <b>in memory only</b> and are never saved. Extraction works for text-based PDFs. "
             "Only values actually found in the report are filled in - nothing is guessed.")

    section_title("Step 1 - Upload your report")
    uploaded = st.file_uploader("Drag and drop a PDF health report here, or click to browse", type=["pdf"],
                                key="report_file")

    if uploaded is None:
        st.session_state.pop("report_data", None)
        st.session_state.pop("report_result", None)
        show_html(f"""
            <div class="hp-grid" style="margin-top:1.2rem">
                <div class="hp-card"><div class="hp-step-num">1</div><h3>Upload</h3><p>Drop a text-based PDF lab or health report.</p></div>
                <div class="hp-card"><div class="hp-step-num">2</div><h3>Review</h3><p>Check the extracted values and edit or complete them.</p></div>
                <div class="hp-card"><div class="hp-step-num">3</div><h3>Predict</h3><p>Run the saved diabetes or heart disease model.</p></div>
            </div>
        """)
        disclaimer_box()
        return

    # Analyse the file only once per upload (the result is kept in session state)
    token = f"{uploaded.name}-{uploaded.size}"
    report = st.session_state.get("report_data")
    if report is None or report.get("token") != token:
        with st.spinner("Reading the PDF..."):
            report = analyse_pdf(uploaded.getvalue(), uploaded.name)
        report["token"] = token
        report["id"] = st.session_state.get("report_counter", 0) + 1
        st.session_state["report_counter"] = report["id"]
        st.session_state["report_data"] = report
        st.session_state.pop("report_result", None)

    # ----- Problems with the file -----
    if report["error"]:
        st.error(report["error"])
        return
    if report["is_scanned"]:
        st.warning(
            "**No readable text was found in this PDF.** It looks like a scanned or image-only document. "
            "Reading scanned pages requires **OCR (optical character recognition)**, which is not part of this "
            "project. Please upload a text-based PDF (for example one downloaded from a lab portal), or enter the "
            "values manually on the Diabetes or Heart Disease pages."
        )
        return

    measurements = report["measurements"]
    found_count = sum(1 for item in measurements.values() if item["value"] is not None)

    st.success(f"Read {report['pages']} page(s) and {report['characters']:,} characters from "
               f"{report['file_name']}. Recognised {found_count} measurement(s).")
    if found_count == 0:
        st.warning("No known measurements were recognised. The report may use different wording. "
                   "You can still enter every value manually below.")

    section_title("Step 2 - Extracted measurements")
    render_extraction_table(measurements)
    st.caption("Extraction is based on text matching and can be wrong. Always compare the values with your original report.")
    with st.expander("View the text extracted from the PDF (first 4,000 characters)"):
        st.text(report["text_preview"])

    # ----- Step 3: choose the disease and review the pre-filled form -----
    section_title("Step 3 - Choose a prediction and review the values")
    choice = st.radio("Which prediction do you want to run?", ["Diabetes", "Heart disease"], horizontal=True,
                      key="report_disease")
    disease = "diabetes" if choice == "Diabetes" else "heart"
    fields = DIABETES_FIELDS if disease == "diabetes" else HEART_FIELDS
    groups = DIABETES_GROUPS if disease == "diabetes" else HEART_GROUPS
    sources = DIABETES_SOURCES if disease == "diabetes" else HEART_SOURCES

    # Fill each field ONLY with a value found in the report; otherwise leave it empty
    initial, hints, missing = {}, {}, []
    for name, field in fields.items():
        source_key = sources.get(name)
        raw_value = measurements[source_key]["value"] if source_key else None
        initial[name] = prefill_for_field(field, raw_value)
        if initial[name] is None:
            hints[name] = "enter manually"
            missing.append(field["label"])
        else:
            hints[name] = "from report"

    if missing:
        st.warning("These required values could not be extracted reliably and must be entered manually: "
                   + ", ".join(missing) + ".")
    if disease == "diabetes":
        st.info("The diabetes model expects the **diastolic** (lower) blood pressure and a 2-hour glucose/insulin style "
                "measurement, so please double-check those. The diabetes pedigree function is a calculated "
                "family-history score that does not appear in standard reports, so it is always entered manually.")
    elif measurements["fbs"]["value"] is None and measurements["glucose"]["value"] is not None:
        st.info(f"A glucose value of {measurements['glucose']['value']:g} mg/dL was found. 'Fasting blood sugar > 120' "
                "is only meaningful for a fasting measurement, so it was not filled in automatically.")

    key_prefix = f"report{report['id']}_{disease}"
    with st.form(f"report_form_{disease}"):
        selected = render_form_groups(fields, groups, key_prefix, initial, hints)
        submitted = st.form_submit_button(f"Run {choice.lower()} prediction", type="primary")

    if submitted:
        errors = validate_inputs(fields, selected)
        if errors:
            st.session_state.pop("report_result", None)
            show_validation_errors(errors)
        else:
            result, prediction_error = make_prediction(disease, selected)
            if prediction_error:
                st.session_state.pop("report_result", None)
                st.error(prediction_error)
            else:
                st.session_state["report_result"] = result

    result = st.session_state.get("report_result")
    if result and result["disease"] == disease:
        render_result_card(result)
    disclaimer_box()


def metric_chart_html():
    """Grouped bar chart comparing both models, built with plain HTML/CSS."""
    metrics = [("Accuracy", "accuracy"), ("Precision", "precision"), ("Recall", "recall"), ("F1-score", "f1")]
    groups = ""
    for label, key in metrics:
        diabetes_value = MODEL_RESULTS["diabetes"][key]
        heart_value = MODEL_RESULTS["heart"][key]
        groups += f"""
            <div class="hp-chart-group">
                <div class="hp-chart-bars">
                    <div class="hp-col" style="--h:{diabetes_value}%"><span>{format_percent(diabetes_value)}</span></div>
                    <div class="hp-col heart" style="--h:{heart_value}%"><span>{format_percent(heart_value)}</span></div>
                </div>
                <div class="hp-chart-label">{label}</div>
            </div>"""
    return f"""
        <div class="hp-model-card">
            <div class="hp-chart">{groups}</div>
            <div class="hp-legend">
                <span><i style="background:#0F9D9A"></i>Diabetes Random Forest</span>
                <span><i style="background:#E11D48"></i>Heart Disease Random Forest</span>
            </div>
        </div>"""


def page_about():
    page_header("About Project", "Objectives, data, algorithms and evaluation results.", "info")

    section_title("Introduction")
    show_html("""
        <div class="hp-model-card"><p style="margin:0;color:#3E5368;line-height:1.7">
        HealthPredict AI is a university AI semester project that wraps two trained machine learning models in a
        professional, easy-to-use web application. Users can enter clinical measurements manually or upload a PDF
        health report; the app extracts the available values, lets the user review and edit them, and then asks the
        saved models for an educational risk estimate.</p></div>
    """)

    section_title("Objectives")
    show_html(f"""
        <div class="hp-grid">
            <div class="hp-card"><div class="hp-card-icon teal">{icon("drop")}</div><h3>Predict diabetes</h3><p>Use 8 clinical features to classify a diabetes outcome.</p></div>
            <div class="hp-card"><div class="hp-card-icon rose">{icon("heart")}</div><h3>Predict heart disease</h3><p>Use 11 clinical features to classify heart disease presence.</p></div>
            <div class="hp-card"><div class="hp-card-icon cyan">{icon("file")}</div><h3>Read health reports</h3><p>Extract measurements from text-based PDF reports for review.</p></div>
            <div class="hp-card"><div class="hp-card-icon navy">{icon("shield")}</div><h3>Stay responsible</h3><p>Present results clearly as educational estimates, never diagnoses.</p></div>
        </div>
    """)

    section_title("Datasets")
    show_html("""
        <div class="hp-grid" style="grid-template-columns:repeat(auto-fit,minmax(300px,1fr))">
            <div class="hp-model-card"><div class="hp-model-head"><h3>Diabetes dataset</h3><span class="hp-tag">768 records</span></div>
                <p style="color:#3E5368;line-height:1.7;margin:0">Eight numeric features (Pregnancies, Glucose, BloodPressure, SkinThickness,
                Insulin, BMI, DiabetesPedigreeFunction, Age) and a binary Outcome. A 0 in Glucose, BloodPressure,
                SkinThickness, Insulin and BMI means "not measured" and is converted to a missing value.</p></div>
            <div class="hp-model-card"><div class="hp-model-head"><h3>Heart disease dataset</h3><span class="hp-tag rose">920 records</span></div>
                <p style="color:#3E5368;line-height:1.7;margin:0">UCI heart disease data. Eleven features are used: age, trestbps, chol, thalch,
                oldpeak (numerical) and sex, cp, fbs, restecg, exang, slope (categorical). The columns ca and thal were
                dropped because of many missing values. The target is 1 when num is greater than 0.</p></div>
        </div>
    """)

    section_title("Algorithms and preprocessing")
    show_html("""
        <div class="hp-grid" style="grid-template-columns:repeat(auto-fit,minmax(300px,1fr))">
            <div class="hp-model-card"><div class="hp-model-head"><h3>Diabetes pipeline</h3></div>
                <p style="color:#3E5368;line-height:1.7;margin:0">Median imputer followed by a Random Forest classifier (100 trees, random_state 42).
                80/20 stratified train-test split.</p></div>
            <div class="hp-model-card"><div class="hp-model-head"><h3>Heart disease pipeline</h3></div>
                <p style="color:#3E5368;line-height:1.7;margin:0">ColumnTransformer: median imputation for numerical features; most-frequent imputation
                and one-hot encoding for categorical features; then a Random Forest classifier (100 trees, random_state 42).
                80/20 stratified train-test split.</p></div>
        </div>
        <p style="color:#64748B;font-size:.88rem;margin-top:.8rem">A Decision Tree was trained as a baseline in the notebooks; Random Forest was selected for the application.</p>
    """)

    section_title("Model evaluation results")
    show_html('<p style="color:#64748B;margin:-.4rem 0 1rem;font-size:.9rem">Actual test-set results. Accuracy is overall; precision, recall and F1-score are for class 1.</p>')
    metric_columns = st.columns(2)
    for column, (key, css_class) in zip(metric_columns, [("diabetes", "teal"), ("heart", "rose")]):
        data = MODEL_RESULTS[key]
        cards = "".join(
            f'<div class="hp-metric {css_class}"><b>{format_percent(value)}</b><span>{label}</span></div>'
            for label, value in [("Accuracy", data["accuracy"]), ("Precision (class 1)", data["precision"]),
                                 ("Recall (class 1)", data["recall"]), ("F1-score (class 1)", data["f1"])])
        with column:
            show_html(f'<div style="font-weight:700;color:#0B2545;margin-bottom:.6rem">{data["name"]}</div>'
                      f'<div class="hp-grid" style="grid-template-columns:repeat(2,1fr)">{cards}</div>')

    show_html('<div class="hp-section-title">Model comparison chart</div>')
    show_html(metric_chart_html())

    section_title("Technologies")
    chips = ["Python", "Streamlit", "Custom CSS", "Pandas", "NumPy", "Scikit-learn", "Joblib", "PyMuPDF"]
    show_html('<div class="hp-chips">' + "".join(f'<span class="hp-chip">{icon("check", 16)}{c}</span>' for c in chips) + "</div>")

    disclaimer_box()
    show_html('<div class="hp-footer">HealthPredict AI · University AI semester project</div>')


# =====================================================================
# 9. MAIN
# =====================================================================

def main():
    st.set_page_config(page_title="HealthPredict AI", page_icon="🩺", layout="wide",
                       initial_sidebar_state="expanded")
    load_css()

    # Remember the current page (the sidebar radio uses this key)
    st.session_state.setdefault("page", "Dashboard")
    render_sidebar()

    page = st.session_state["page"]
    if page == "Dashboard":
        page_dashboard()
    elif page == "Diabetes Prediction":
        page_diabetes()
    elif page == "Heart Disease Prediction":
        page_heart()
    elif page == "Health Report Analysis":
        page_report()
    else:
        page_about()


if __name__ == "__main__":
    main()
