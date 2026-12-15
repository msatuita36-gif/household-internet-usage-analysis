import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import silhouette_score

st.set_page_config(page_title="Household Internet Usage Analysis", page_icon="🌐", layout="wide")
st.title("Household Internet Usage Patterns")
st.caption("Nueva Era, Veruela, Agusan del Sur | Data Mining Research Dashboard")

st.info("This dashboard is a research tool. Upload your actual Google Forms CSV to display results. No sample or fabricated survey results are included.")

ALIASES = {
    "household_size": ["household_size", "How many people live in your household?"],
    "household_internet_users": ["household_internet_users", "How many household members use the internet?"],
    "connection_type": ["connection_type", "What type of internet connection does your household mainly use?"],
    "daily_usage_hours": ["daily_usage_hours", "About how many hours per day is the internet used in your household?"],
    "main_online_activity": ["main_online_activity", "What is the main purpose of internet use in your household?"],
    "monthly_internet_expense": ["monthly_internet_expense", "About how much does your household spend on internet per month?"],
    "connection_reliability": ["connection_reliability", "How reliable is your household's internet connection?"],
    "common_connection_problem": ["common_connection_problem", "What internet problem does your household experience most often?"],
    "internet_access_frequency": ["internet_access_frequency", "How often does your household access the internet?"]
}

def normalize_columns(df):
    df = df.copy()
    lower_map = {str(c).strip().lower(): c for c in df.columns}
    rename = {}
    for target, choices in ALIASES.items():
        for choice in choices:
            found = lower_map.get(choice.lower())
            if found is not None:
                rename[found] = target
                break
    return df.rename(columns=rename)

def numeric_from_range(series):
    # Convert common survey ranges to approximate midpoint values for exploratory clustering only.
    mapping = {
        "less than 1": 0.5, "1–3": 2, "1-3": 2, "4–6": 5, "4-6": 5,
        "7–10": 8.5, "7-10": 8.5, "more than 10": 11,
        "below php 500": 250, "below ₱500": 250, "php 500–999": 749.5,
        "php 500-999": 749.5, "₱500–₱999": 749.5, "₱500-₱999": 749.5,
        "php 1,000–1,499": 1249.5, "php 1,000-1,499": 1249.5,
        "₱1,000–₱1,499": 1249.5, "₱1,000-₱1,499": 1249.5,
        "php 1,500 or more": 1500, "₱1,500 or more": 1500,
        "no expense": 0, "not sure": np.nan, "no access": np.nan
    }
    def convert(v):
        if pd.isna(v): return np.nan
        s = str(v).strip().lower()
        if s in mapping: return mapping[s]
        cleaned = s.replace("php", "").replace("₱", "").replace(",", "").replace("hours", "").strip()
        try: return float(cleaned)
        except: return np.nan
    return series.map(convert)

uploaded = st.sidebar.file_uploader("Upload Google Forms CSV", type=["csv"])
if uploaded is None:
    st.warning("No dataset uploaded yet. Export your Google Forms responses as CSV, then upload the file here.")
    st.subheader("Expected survey fields")
    st.write("household_size, household_internet_users, connection_type, daily_usage_hours, main_online_activity, monthly_internet_expense, connection_reliability, common_connection_problem, internet_access_frequency")
    st.write("You can begin with the survey_questions.csv file included in this project as a question guide. It is not a dataset.")
    st.stop()

try:
    raw = pd.read_csv(uploaded)
except Exception as e:
    st.error(f"Could not read the CSV file: {e}")
    st.stop()

df = normalize_columns(raw)
st.sidebar.success(f"Loaded {len(df)} records")
page = st.sidebar.radio("Dashboard pages", ["Overview", "Data Exploration", "Data Mining Analysis", "Insights & Decision Support", "Reports"])

if len(df) == 0:
    st.error("The uploaded file has no records.")
    st.stop()

if page == "Overview":
    st.header("Dataset Overview")
    c1,c2,c3 = st.columns(3)
    c1.metric("Survey records", f"{len(df):,}")
    c2.metric("Available columns", f"{len(df.columns):,}")
    c3.metric("Missing cells", f"{int(df.isna().sum().sum()):,}")
    st.write("Preview of uploaded responses")
    st.dataframe(df.head(20), use_container_width=True)
    st.caption("Check that one row represents one household and that no personal identifiers are included.")

elif page == "Data Exploration":
    st.header("Data Exploration")
    st.subheader("Missing values")
    missing = df.isna().sum().rename("missing_count").to_frame()
    missing["missing_percent"] = (missing["missing_count"] / len(df) * 100).round(1)
    st.dataframe(missing, use_container_width=True)
    st.subheader("Categorical distributions")
    categorical = [c for c in ["connection_type","main_online_activity","connection_reliability","common_connection_problem","internet_access_frequency"] if c in df.columns]
    if categorical:
        selected = st.selectbox("Choose a field", categorical)
        counts = df[selected].fillna("Not answered").astype(str).value_counts().reset_index()
        counts.columns = [selected, "responses"]
        fig = px.bar(counts, x=selected, y="responses", title=f"Responses by {selected}")
        st.plotly_chart(fig, use_container_width=True)
    else:
        st.info("No recognized categorical fields found. Check your CSV column headings.")
    st.subheader("Numeric summary")
    numeric = df.select_dtypes(include=np.number)
    if not numeric.empty:
        st.dataframe(numeric.describe().T, use_container_width=True)
    else:
        st.info("No numeric columns detected in the uploaded CSV.")

elif page == "Data Mining Analysis":
    st.header("Data Mining Analysis – K-means Clustering")
    features = []
    work = pd.DataFrame(index=df.index)
    for col in ["household_size", "household_internet_users"]:
        if col in df.columns:
            work[col] = pd.to_numeric(df[col], errors="coerce")
            features.append(col)
    if "daily_usage_hours" in df.columns:
        work["daily_usage_hours_numeric"] = numeric_from_range(df["daily_usage_hours"])
        features.append("daily_usage_hours_numeric")
    if "monthly_internet_expense" in df.columns:
        work["monthly_internet_expense_numeric"] = numeric_from_range(df["monthly_internet_expense"])
        features.append("monthly_internet_expense_numeric")
    if len(features) < 2:
        st.warning("At least two recognized numeric or convertible fields are needed for clustering. Use the expected field names or review the uploaded CSV.")
    else:
        clean = work[features].dropna()
        st.write(f"Complete records available for clustering: {len(clean)}")
        st.caption("Range responses are converted to approximate midpoints for exploratory clustering. This simplification must be disclosed in the research methodology.")
        if len(clean) < 6 or clean.nunique().max() <= 1:
            st.warning("There are too few complete records or too little variation for a meaningful K-means analysis. Collect more suitable data or report descriptive statistics only.")
        else:
            scaler = StandardScaler()
            X = scaler.fit_transform(clean)
            max_k = min(6, len(clean)-1)
            k = st.slider("Number of clusters (k)", min_value=2, max_value=max_k, value=min(3,max_k))
            model = KMeans(n_clusters=k, random_state=42, n_init=10)
            labels = model.fit_predict(X)
            clustered = clean.copy()
            clustered["cluster"] = labels.astype(str)
            score = silhouette_score(X, labels) if len(set(labels)) > 1 and len(clean) > k else np.nan
            st.metric("Silhouette score", "Not available" if pd.isna(score) else f"{score:.3f}")
            st.dataframe(clustered.groupby("cluster").mean(numeric_only=True).round(2), use_container_width=True)
            if len(features) >= 2:
                fig = px.scatter(clustered, x=features[0], y=features[1], color="cluster", title="Household clusters (first two selected features)")
                st.plotly_chart(fig, use_container_width=True)
            st.download_button("Download clustered records", clustered.to_csv(index=False).encode("utf-8"), "household_internet_clusters.csv", "text/csv")

elif page == "Insights & Decision Support":
    st.header("Insights & Decision Support")
    st.write("The following summaries are generated from the uploaded responses and should be interpreted cautiously.")
    for col, label in [("connection_type","Most reported connection type"),("main_online_activity","Most reported main online activity"),("common_connection_problem","Most reported connection problem")]:
        if col in df.columns and df[col].notna().any():
            top = df[col].dropna().astype(str).value_counts()
            st.metric(label, top.index[0], f"{int(top.iloc[0])} responses")
    if "connection_reliability" in df.columns:
        st.subheader("Reported connection reliability")
        counts = df["connection_reliability"].fillna("Not answered").astype(str).value_counts().reset_index()
        counts.columns = ["reliability", "responses"]
        st.plotly_chart(px.pie(counts, names="reliability", values="responses"), use_container_width=True)
    st.info("Potential decision-support use: summarize frequently reported connection concerns for community discussion. This survey alone cannot prove network speed, coverage, or provider performance.")

elif page == "Reports":
    st.header("Reports and Downloads")
    st.download_button("Download uploaded data", df.to_csv(index=False).encode("utf-8"), "household_internet_usage_data.csv", "text/csv")
    summary = [
        "Household Internet Usage Patterns – Data Summary",
        f"Survey records: {len(df)}",
        f"Columns: {len(df.columns)}",
        f"Missing cells: {int(df.isna().sum().sum())}",
        "",
        "Category summaries:"
    ]
    for col in ["connection_type","main_online_activity","connection_reliability","common_connection_problem"]:
        if col in df.columns:
            summary.append(f"\n{col}:\n{df[col].fillna('Not answered').astype(str).value_counts().to_string()}")
    st.download_button("Download text summary", "\n".join(summary), "internet_usage_summary.txt", "text/plain")
