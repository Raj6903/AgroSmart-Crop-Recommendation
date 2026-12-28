from pathlib import Path

import joblib
import pandas as pd
import plotly.express as px
import streamlit as st

BASE_DIR = Path(__file__).parent
MODEL_PATH = BASE_DIR / "models" / "crop_model.pkl"
RESULTS_PATH = BASE_DIR / "models" / "model_results.csv"
DATA_PATH = BASE_DIR / "dataset" / "Crop_recommendation.csv"

# Edit these with your own details
STUDENT_NAME = "Rajnandini Patil"
COLLEGE_NAME = "KLS GOGTE INSTITUTE OF TECHNOLOGY"
COURSE_NAME = "Data Science and Visualization"

GREEN = "#2F5D3A"
LABELS = {
    "N": "Nitrogen (N)", "P": "Phosphorus (P)", "K": "Potassium (K)",
    "temperature": "Temperature (°C)", "humidity": "Humidity (%)",
    "ph": "Soil pH", "rainfall": "Rainfall (mm)",
}

st.set_page_config(page_title="AgroSmart", layout="wide")


@st.cache_resource
def load_bundle():
    return joblib.load(MODEL_PATH)


@st.cache_data
def load_data():
    return pd.read_csv(DATA_PATH)


def show_chart(fig):
    fig.update_layout(
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        margin=dict(l=10, r=10, t=30, b=10),
    )
    st.plotly_chart(fig, width="stretch")


def home_page():
    st.title("AgroSmart")
    st.markdown("#### Which crop suits your field's soil and weather?")
    st.write(
        "AgroSmart compares your soil test and weather readings with 2,200 "
        "labelled examples covering 22 crops, and lists the closest matches."
    )
    if st.button("Check a field", type="primary"):
        st.switch_page(RECOMMEND)

    st.divider()
    steps = st.columns(3)
    content = [
        ("1. Measure", "Get N, P, K and pH from a soil test. Note the temperature, humidity and rainfall."),
        ("2. Enter", "Type the seven values on the Recommend page."),
        ("3. Compare", "Review the top matches against typical values for that crop."),
    ]
    for column, (heading, text) in zip(steps, content):
        with column:
            st.subheader(heading)
            st.write(text)


def recommend_page():
    st.title("Recommend a crop")
    st.write("Enter the readings for one field.")
    bundle = load_bundle()
    model = bundle["model"]

    with st.form("inputs"):
        soil, weather = st.columns(2, gap="large")
        with soil:
            st.subheader("Soil")
            n = st.number_input(LABELS["N"], 0.0, 300.0, 90.0)
            p = st.number_input(LABELS["P"], 0.0, 300.0, 42.0)
            k = st.number_input(LABELS["K"], 0.0, 300.0, 43.0)
            ph = st.number_input(LABELS["ph"], 0.0, 14.0, 6.5, step=0.1)
        with weather:
            st.subheader("Weather")
            temperature = st.number_input(LABELS["temperature"], -10.0, 60.0, 21.0, step=0.5)
            humidity = st.number_input(LABELS["humidity"], 0.0, 100.0, 82.0)
            rainfall = st.number_input(LABELS["rainfall"], 0.0, 500.0, 203.0)
        submitted = st.form_submit_button("Recommend crop", type="primary")

    if not submitted:
        return

    values = {
        "N": n, "P": p, "K": k, "temperature": temperature,
        "humidity": humidity, "ph": ph, "rainfall": rainfall,
    }
    sample = pd.DataFrame([values])[bundle["features"]]

    for name, value in values.items():
        low, high = bundle["ranges"][name]
        if not low <= value <= high:
            st.warning(
                f"{LABELS[name]}: {value:g} is outside the training range "
                f"({low:.1f} to {high:.1f}). Treat this result with caution."
            )

    scores = model.predict_proba(sample)[0]
    top3 = pd.Series(scores, index=model.classes_).nlargest(3)
    best = top3.index[0]

    result, comparison = st.columns([1, 1.3], gap="large")
    with result:
        st.subheader(f"Best match: {best.title()}")
        for crop, score in top3.items():
            st.progress(float(score), text=f"{crop.title()}: {score:.0%}")
        st.caption("Model scores, not the chance of a successful harvest.")

    with comparison:
        st.subheader(f"Your field and typical {best}")
        data = load_data()
        typical = data[data["label"] == best][bundle["features"]].median()
        table = pd.DataFrame({
            "Measure": [LABELS[f] for f in bundle["features"]],
            "Your value": [values[f] for f in bundle["features"]],
            "Typical (median)": typical.round(1).values,
        })
        st.dataframe(table, hide_index=True, width="stretch")


def data_page():
    st.title("Explore the data")
    data = load_data()
    features = [c for c in data.columns if c != "label"]

    a, b, c = st.columns(3)
    a.metric("Records", f"{len(data):,}")
    b.metric("Crops", data["label"].nunique())
    c.metric("Missing values", int(data.isnull().sum().sum()))

    feature = st.selectbox("Measure", features, format_func=LABELS.get)

    st.subheader("Range by crop")
    order = data.groupby("label")[feature].median().sort_values().index.tolist()
    fig = px.box(data, x="label", y=feature, category_orders={"label": order},
                 labels={"label": "Crop", feature: LABELS[feature]},
                 color_discrete_sequence=[GREEN])
    show_chart(fig)

    left, right = st.columns(2, gap="large")
    with left:
        st.subheader("Distribution")
        show_chart(px.histogram(data, x=feature, nbins=30, labels={feature: LABELS[feature]},
                                color_discrete_sequence=[GREEN]))
    with right:
        st.subheader("Correlation")
        show_chart(px.imshow(data[features].corr().round(2), text_auto=True,
                             color_continuous_scale="BrBG", zmin=-1, zmax=1))


def model_page():
    st.title("Model performance")
    st.write(
        "Three algorithms were compared. The final model was chosen by 5-fold "
        "cross-validation on training data, then checked on 440 unseen rows."
    )
    results = pd.read_csv(RESULTS_PATH)
    scores = [c for c in results.columns if c != "Model"]
    st.dataframe(results.style.format({c: "{:.2%}" for c in scores}),
                 hide_index=True, width="stretch")

    long = results.melt(id_vars="Model", value_vars=["CV Accuracy", "Test Accuracy"],
                        var_name="Measure", value_name="Accuracy")
    fig = px.bar(long, x="Model", y="Accuracy", color="Measure", barmode="group",
                 color_discrete_sequence=[GREEN, "#B9975B"])
    fig.update_yaxes(range=[0, 1], tickformat=".0%")
    show_chart(fig)

    bundle = load_bundle()
    model = bundle["model"]
    if hasattr(model, "feature_importances_"):
        st.subheader("Which measures the model relies on")
        importance = pd.Series(
            model.feature_importances_,
            index=[LABELS[f] for f in bundle["features"]],
        ).sort_values()
        fig = px.bar(x=importance.values, y=importance.index, orientation="h",
                     labels={"x": "Importance", "y": ""},
                     color_discrete_sequence=[GREEN])
        show_chart(fig)
        st.caption("Importance shows what the model uses, not what causes a crop to grow.")


def about_page():
    st.title("About this project")
    st.write(f"Built by **{STUDENT_NAME}**, {COLLEGE_NAME}, for the {COURSE_NAME} course.")

    st.subheader("Method")
    st.markdown(
        "Data quality checks, exploratory analysis, an 80/20 stratified split, "
        "comparison of Decision Tree, Random Forest and SVM, and deployment with Streamlit."
    )
    st.subheader("Data")
    st.markdown(
        "[Crop Recommendation Dataset](https://www.kaggle.com/datasets/atharvaingle/crop-recommendation-dataset) "
        "by Atharva Ingle on Kaggle."
    )
    st.subheader("Limitations")
    st.markdown(
        "- The model knows only the 22 crops in its data.\n"
        "- It ignores soil type, irrigation, season, pests and market prices.\n"
        "- High test accuracy on this dataset does not guarantee accuracy on real farms.\n"
        "- Confirm any farming decision with a local agriculture expert."
    )


HOME = st.Page(home_page, title="Home", default=True)
RECOMMEND = st.Page(recommend_page, title="Recommend", url_path="recommend")
pages = [
    HOME,
    RECOMMEND,
    st.Page(data_page, title="Data", url_path="data"),
    st.Page(model_page, title="Models", url_path="models"),
    st.Page(about_page, title="About", url_path="about"),
]
st.navigation(pages, position="top").run()