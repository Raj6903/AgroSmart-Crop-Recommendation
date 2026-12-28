from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

MODEL_PATH = Path(__file__).parent / "models" / "crop_model.pkl"

st.set_page_config(page_title="AgroSmart", page_icon="🌱", layout="wide")


@st.cache_resource
def load_bundle():
    """Load the saved model once and reuse it."""
    return joblib.load(MODEL_PATH)


def home_page():
    st.title("🌱 AgroSmart")
    st.subheader("Data-driven crop recommendation using machine learning")
    st.write(
        "Enter your soil and weather values, and AgroSmart suggests which crop "
        "best matches the patterns in its training data."
    )

    bundle = load_bundle()
    col1, col2, col3 = st.columns(3)
    col1.metric("Crops", len(bundle["model"].classes_))
    col2.metric("Input features", len(bundle["features"]))
    col3.metric("Model", bundle["model_name"])

    st.markdown(
        """
        ### How to use
        1. Open **Crop Recommendation** in the sidebar.
        2. Enter the seven values from your soil test and local weather.
        3. Click **Recommend crop**.
        """
    )
    st.info("This is a student prototype. Please confirm decisions with a local agriculture expert.")


def recommend_page():
    st.title("Crop Recommendation")
    bundle = load_bundle()
    model = bundle["model"]

    with st.form("inputs"):
        soil, weather = st.columns(2)
        with soil:
            st.subheader("Soil")
            n = st.number_input("Nitrogen (N)", 0.0, 300.0, 90.0)
            p = st.number_input("Phosphorus (P)", 0.0, 300.0, 42.0)
            k = st.number_input("Potassium (K)", 0.0, 300.0, 43.0)
            ph = st.number_input("Soil pH", 0.0, 14.0, 6.5, step=0.1)
        with weather:
            st.subheader("Weather")
            temperature = st.number_input("Temperature (°C)", -10.0, 60.0, 21.0, step=0.5)
            humidity = st.number_input("Humidity (%)", 0.0, 100.0, 82.0)
            rainfall = st.number_input("Rainfall (mm)", 0.0, 500.0, 203.0)
        submitted = st.form_submit_button("Recommend crop", type="primary")

    if not submitted:
        return

    values = {
        "N": n, "P": p, "K": k, "temperature": temperature,
        "humidity": humidity, "ph": ph, "rainfall": rainfall,
    }
    sample = pd.DataFrame([values])[bundle["features"]]

    # Warn when a value is outside what the model learned from
    for name, value in values.items():
        low, high = bundle["ranges"][name]
        if not low <= value <= high:
            st.warning(
                f"{name} = {value:g} is outside the training range "
                f"({low:.1f} to {high:.1f}). This prediction may be unreliable."
            )

    scores = model.predict_proba(sample)[0]
    top3 = pd.Series(scores, index=model.classes_).nlargest(3)

    st.success(f"### Recommended crop: {top3.index[0].title()}")

    st.subheader("Top 3 matches")
    for crop, score in top3.items():
        st.progress(float(score), text=f"{crop.title()}: {score:.0%}")
    st.caption("These are model scores, not the chance of a successful harvest.")


pages = [
    st.Page(home_page, title="Home", icon="🏠", default=True),
    st.Page(recommend_page, title="Crop Recommendation", icon="🌾"),
]
st.navigation(pages).run()