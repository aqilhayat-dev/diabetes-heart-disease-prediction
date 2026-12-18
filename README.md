# HealthPredict AI

Streamlit app for diabetes and heart disease prediction using the saved Random Forest pipelines in `models/`.

## Setup (VS Code terminal, from this folder)

Windows:
```
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```
macOS / Linux:
```
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```
Or press F5 in VS Code (select the .venv interpreter first: Ctrl+Shift+P > "Python: Select Interpreter").

Requires Python 3.11+ (pandas 3). Do not retrain: the app loads `models/*.pkl` as they are.
