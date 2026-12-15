# Household Internet Usage Patterns – Streamlit Dashboard

Research title: Analysis of Household Internet Usage Patterns Using Data Mining in Nueva Era, Veruela, Agusan del Sur

## Files
- `app.py` – Streamlit dashboard source code
- `requirements.txt` – required Python packages
- `survey_questions.csv` – survey question guide (not survey responses)
- `household_internet_template.csv` – blank example data structure

## Run locally
1. Install Python.
2. Open a terminal in this folder.
3. Run: `pip install -r requirements.txt`
4. Run: `streamlit run app.py`

## Deploy using Streamlit Community Cloud
1. Extract this ZIP.
2. Upload `app.py`, `requirements.txt`, `README.md`, and the CSV guide/template to a GitHub repository.
3. In Streamlit Community Cloud, create a new app and select that repository.
4. Set the main file path to `app.py`.
5. Deploy.

## Add actual survey data
1. Collect responses using your adviser-approved Google Form.
2. Export responses from Google Forms as CSV.
3. Upload the CSV using the dashboard sidebar.

The dashboard does not contain fabricated results. Clustering is attempted only when enough complete and varying records are available. Range answers are converted to approximate midpoints for exploratory analysis; disclose this in the paper and consider whether this approach is suitable with your adviser.
