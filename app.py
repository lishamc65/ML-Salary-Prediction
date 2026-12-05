from pathlib import Path
import joblib
import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "best_salary_model.pkl"
DATA_PATH = BASE_DIR / "Salary_Data.csv"

st.set_page_config(page_title="Salary Prediction System", page_icon="💼", layout="wide")


def load_css(filename):
    path = BASE_DIR / filename
    if path.exists():
        st.markdown(f"<style>{path.read_text(encoding='utf-8')}</style>", unsafe_allow_html=True)

# Keep both stylesheets from the supplied project. app_theme.css retains the
# blue styling originally embedded in app.py; style.css preserves the original CSS file.
load_css("style.css")
load_css("app_theme.css")

@st.cache_resource
def load_model():
    if not MODEL_PATH.exists():
        st.error("Model file not found. Run: python train_model.py")
        st.stop()
    return joblib.load(MODEL_PATH)

@st.cache_data
def load_dataset():
    return pd.read_csv(DATA_PATH)

model = load_model()
data = load_dataset()

st.title("💼 Employee Salary Prediction System")
st.markdown("### Predict salary using Machine Learning + Explainable AI")
st.write("---")
st.sidebar.header("Employee Details")

age = st.sidebar.slider("Age", 18, 65, 25)
experience = st.sidebar.slider("Years of Experience", 0.0, 40.0, 2.0, 0.5)
education_options = sorted(data["Education Level"].dropna().astype(str).unique().tolist())
gender_options = sorted(data["Gender"].dropna().astype(str).unique().tolist())
job_options = sorted(data["Job Title"].dropna().astype(str).unique().tolist())

default_education = education_options.index("Bachelor's") if "Bachelor's" in education_options else 0
default_gender = gender_options.index("Female") if "Female" in gender_options else 0
default_job = job_options.index("Software Engineer") if "Software Engineer" in job_options else 0
education = st.sidebar.selectbox("Education Level", education_options, index=default_education)
gender = st.sidebar.radio("Gender", gender_options, index=default_gender)
job_title = st.sidebar.selectbox("Job Title", job_options, index=default_job)

if st.sidebar.button("Predict Salary"):
    input_df = pd.DataFrame([{
        "Age": age,
        "Gender": gender,
        "Education Level": education,
        "Job Title": job_title,
        "Years of Experience": experience,
    }])
    prediction = float(model.predict(input_df)[0])
    st.success(f"Predicted Salary: {prediction:,.2f}")
    st.balloons()

    col1, col2, col3 = st.columns(3)
    col1.metric("Age", age)
    col2.metric("Experience", f"{experience:g} years")
    col3.metric("Predicted Salary", f"{prediction:,.2f}")
    st.caption("Salary is displayed in the dataset's original units; the dataset does not specify a currency.")
    st.write("---")

    st.subheader("📈 Salary Analysis")
    graph_data = pd.DataFrame({"Category": ["Predicted Salary", "Illustrative 20% Increase"], "Salary": [prediction, prediction * 1.2]})
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.bar(graph_data["Category"], graph_data["Salary"])
    ax.set_ylabel("Salary (dataset units)")
    ax.set_title("Salary Comparison")
    ax.ticklabel_format(style="plain", axis="y")
    st.pyplot(fig)
    plt.close(fig)

    st.subheader("📊 Illustrative Career Salary Growth")
    growth = pd.DataFrame({"Years": [1, 2, 3, 4, 5], "Illustrative Salary": [prediction * 0.8, prediction * 0.9, prediction, prediction * 1.1, prediction * 1.2]})
    st.line_chart(growth.set_index("Years"))
    st.caption("The growth chart is an illustration based on the predicted salary, not a separate model forecast.")

    st.subheader("🧠 SHAP Model Explanation")
    try:
        import shap
        preprocessor = model.named_steps["preprocessor"]
        estimator = model.named_steps["model"]
        transformed = preprocessor.transform(input_df)
        feature_names = preprocessor.get_feature_names_out()
        explainer = shap.TreeExplainer(estimator)
        shap_values = explainer(transformed, check_additivity=False)
        explanation = shap.Explanation(
            values=shap_values.values[0],
            base_values=shap_values.base_values[0],
            data=transformed[0],
            feature_names=feature_names,
        )
        fig_shap, ax_shap = plt.subplots(figsize=(10, 6))
        shap.plots.waterfall(explanation, max_display=12, show=False)
        st.pyplot(plt.gcf())
        plt.close(plt.gcf())
    except Exception as error:
        st.info(f"SHAP explanation could not be displayed in this environment: {error}")

st.write("---")
st.caption("Built using Python, Pandas, Scikit-learn, Streamlit and SHAP")
