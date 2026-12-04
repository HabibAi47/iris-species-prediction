from __future__ import annotations

import pandas as pd
import streamlit as st
from sklearn.datasets import load_iris
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier


st.set_page_config(
    page_title="Iris Classifier",
    page_icon="🌿",
    layout="wide",
    initial_sidebar_state="expanded",
)

FEATURES = [
    "sepal length (cm)",
    "sepal width (cm)",
    "petal length (cm)",
    "petal width (cm)",
]
MODEL_NAMES = ["K-Nearest Neighbors", "Logistic Regression", "Decision Tree"]


@st.cache_data
def load_iris_data() -> tuple[pd.DataFrame, list[str]]:
    iris = load_iris(as_frame=True)
    frame = iris.frame.copy()
    class_names = iris.target_names.tolist()
    frame["species"] = frame["target"].map(dict(enumerate(class_names)))
    return frame, class_names


def build_models(neighbors: int, seed: int) -> dict[str, object]:
    return {
        "K-Nearest Neighbors": make_pipeline(
            StandardScaler(),
            KNeighborsClassifier(n_neighbors=neighbors),
        ),
        "Logistic Regression": make_pipeline(
            StandardScaler(),
            LogisticRegression(max_iter=1000, random_state=seed),
        ),
        "Decision Tree": DecisionTreeClassifier(random_state=seed),
    }


@st.cache_data
def evaluate_models(
    test_fraction: float, seed: int, neighbors: int
) -> tuple[dict[str, float], dict[str, list[int]], list[int]]:
    frame, _ = load_iris_data()
    features = frame[FEATURES]
    target = frame["target"]
    x_train, x_test, y_train, y_test = train_test_split(
        features,
        target,
        test_size=test_fraction,
        random_state=seed,
        stratify=target,
    )

    scores: dict[str, float] = {}
    predictions: dict[str, list[int]] = {}
    for name, model in build_models(neighbors, seed).items():
        model.fit(x_train, y_train)
        predicted = model.predict(x_test)
        scores[name] = float(accuracy_score(y_test, predicted))
        predictions[name] = predicted.tolist()

    return scores, predictions, y_test.tolist()


def make_selected_model(name: str, neighbors: int, seed: int):
    return build_models(neighbors, seed)[name]


def main() -> None:
    frame, class_names = load_iris_data()

    with st.sidebar:
        st.markdown("## 🌿 Iris Classifier")
        st.caption("Explore the dataset and predict a flower species.")
        st.divider()
        st.markdown("### Experiment settings")
        test_percent = st.slider(
            "Test set size",
            min_value=10,
            max_value=40,
            value=20,
            step=5,
            help="The same stratified split is used to compare every model.",
        )
        seed = st.number_input(
            "Random seed",
            min_value=0,
            max_value=9999,
            value=42,
            step=1,
        )
        neighbors = st.slider(
            "Neighbors for KNN",
            min_value=1,
            max_value=15,
            value=5,
            step=1,
            help="Used only by the K-Nearest Neighbors model.",
        )

    scores, predictions, y_test_values = evaluate_models(
        test_percent / 100,
        int(seed),
        neighbors,
    )
    best_model_name = max(MODEL_NAMES, key=lambda model_name: scores[model_name])

    st.markdown(
        """
        <div class="hero">
            <div class="eyebrow">A small, interactive machine learning project</div>
            <h1>Meet the Iris classifier</h1>
            <p>Adjust four flower measurements, compare three models, and see how each
            one learns to distinguish setosa, versicolor, and virginica.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    metric_columns = st.columns(4)
    metric_columns[0].metric("Flowers", f"{len(frame):,}")
    metric_columns[1].metric("Species", f"{len(class_names)}")
    metric_columns[2].metric("Measurements", f"{len(FEATURES)}")
    metric_columns[3].metric(
        "Top holdout score",
        f"{scores[best_model_name]:.1%}",
        help=f"Best result on the current stratified test split: {best_model_name}.",
    )

    st.markdown(
        """
        <style>
        .block-container {padding-top: 2.2rem; padding-bottom: 3rem; max-width: 1320px;}
        .hero {
            background: linear-gradient(120deg, #153c36 0%, #226254 52%, #4f8c70 100%);
            border-radius: 22px; padding: 2rem 2.2rem; color: #f4f8f1;
            margin: 1.2rem 0 1.5rem 0;
        }
        .hero h1 {color: #fff; margin: .2rem 0 .5rem 0; font-size: 2.55rem;}
        .hero p {color: #e4eee6; max-width: 790px; font-size: 1.03rem; margin-bottom: .2rem;}
        .eyebrow {text-transform: uppercase; letter-spacing: .13em; font-size: .72rem;
                  font-weight: 700; color: #d5e8d8;}
        [data-testid="stMetric"] {
            background: #f7faf7; border: 1px solid #e3ece5; padding: 1rem 1.1rem;
            border-radius: 16px;
        }
        div[data-testid="stTabs"] button {font-weight: 600;}
        </style>
        """,
        unsafe_allow_html=True,
    )

    predict_tab, explore_tab, evaluate_tab = st.tabs(
        ["🔎  Predict a species", "🌱  Explore the data", "📊  Model performance"]
    )

    with predict_tab:
        left, right = st.columns([1.05, 0.95], gap="large")
        with left:
            st.subheader("Enter flower measurements")
            st.caption(
                "Use the sliders to describe a flower. Measurements are in centimeters."
            )
            input_columns = st.columns(2)
            example_values = [6.3, 2.3, 4.4, 1.3]
            values: list[float] = []
            for index, feature in enumerate(FEATURES):
                minimum = float(frame[feature].min())
                maximum = float(frame[feature].max())
                default = min(max(example_values[index], minimum), maximum)
                with input_columns[index % 2]:
                    value = st.slider(
                        feature.replace(" (cm)", "").title(),
                        min_value=minimum,
                        max_value=maximum,
                        value=default,
                        step=0.1,
                        format="%.1f cm",
                        key=f"measurement_{index}",
                    )
                values.append(float(value))

            chosen_model = st.selectbox(
                "Model for prediction",
                options=["Best on current test split", *MODEL_NAMES],
                help="The best option is selected by holdout accuracy.",
            )
            model_name = (
                best_model_name
                if chosen_model == "Best on current test split"
                else chosen_model
            )

        with right:
            st.subheader("Prediction")
            training_model = make_selected_model(model_name, neighbors, int(seed))
            training_model.fit(frame[FEATURES], frame["target"])
            sample = pd.DataFrame([values], columns=FEATURES)
            predicted_index = int(training_model.predict(sample)[0])
            predicted_species = class_names[predicted_index]
            probabilities = training_model.predict_proba(sample)[0]
            confidence = float(probabilities[predicted_index])

            st.markdown(
                f"""
                <div style="background:#f2f8f2;border:1px solid #dcebdd;border-radius:18px;
                            padding:1.4rem 1.5rem;margin:.25rem 0 1rem 0">
                    <div style="color:#48705d;font-size:.85rem;font-weight:700;
                                text-transform:uppercase;letter-spacing:.08em">
                        Predicted species
                    </div>
                    <div style="color:#173e35;font-size:2rem;font-weight:750;
                                margin:.2rem 0">{predicted_species.title()}</div>
                    <div style="color:#547061">Model confidence: {confidence:.1%}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )
            probability_frame = pd.DataFrame(
                {"Probability": probabilities},
                index=[name.title() for name in class_names],
            )
            st.caption(f"Probability by species · {model_name}")
            st.bar_chart(probability_frame, horizontal=True, height=190)
            st.info(
                "Confidence is the model's estimated probability for its prediction. "
                "It is not a guarantee."
            )

    with explore_tab:
        st.subheader("Explore the 150 flower measurements")
        summary_columns = st.columns(3)
        for column, name in zip(summary_columns, class_names):
            count = int((frame["species"] == name).sum())
            column.metric(name.title(), f"{count} flowers")

        chart_left, chart_right = st.columns([1.1, 0.9], gap="large")
        with chart_left:
            x_feature = st.selectbox(
                "Horizontal axis",
                options=FEATURES,
                index=2,
                key="x_feature",
            )
            y_feature = st.selectbox(
                "Vertical axis",
                options=FEATURES,
                index=3,
                key="y_feature",
            )
            st.scatter_chart(
                frame,
                x=x_feature,
                y=y_feature,
                color="species",
                height=370,
            )
        with chart_right:
            st.markdown("#### Feature summary")
            summary = frame[FEATURES].describe().T
            summary = summary.rename(
                columns={
                    "mean": "Average",
                    "std": "Std. dev.",
                    "min": "Minimum",
                    "max": "Maximum",
                }
            )[["Average", "Std. dev.", "Minimum", "Maximum"]]
            st.dataframe(
                summary.style.format("{:.2f}"),
                width="stretch",
                height=370,
            )

        with st.expander("View all rows"):
            st.dataframe(frame, hide_index=True, width="stretch")

    with evaluate_tab:
        st.subheader("Compare the three classifiers")
        st.caption(
            f"All models use the same stratified holdout: {test_percent}% test data "
            f"and random seed {int(seed)}. KNN and logistic regression use standardized "
            "features."
        )
        comparison = pd.DataFrame(
            {
                "Model": MODEL_NAMES,
                "Accuracy": [scores[name] for name in MODEL_NAMES],
            }
        ).sort_values("Accuracy", ascending=False, ignore_index=True)
        score_column, report_column = st.columns([0.8, 1.2], gap="large")
        with score_column:
            st.markdown("#### Holdout accuracy")
            st.bar_chart(comparison.set_index("Model"), horizontal=True, height=260)
            st.dataframe(
                comparison.style.format({"Accuracy": "{:.1%}"}),
                hide_index=True,
                width="stretch",
            )
            st.success(f"Current top model: {best_model_name}")

        with report_column:
            report_model = st.selectbox(
                "Show detailed results for",
                options=MODEL_NAMES,
                index=MODEL_NAMES.index(best_model_name),
            )
            model_predictions = predictions[report_model]
            report = classification_report(
                y_test_values,
                model_predictions,
                labels=list(range(len(class_names))),
                target_names=class_names,
                output_dict=True,
                zero_division=0,
            )
            report_frame = pd.DataFrame(report).T.loc[
                class_names, ["precision", "recall", "f1-score", "support"]
            ]
            report_frame.index = [name.title() for name in report_frame.index]
            st.markdown("#### Per-species report")
            st.dataframe(
                report_frame.style.format(
                    {
                        "precision": "{:.2f}",
                        "recall": "{:.2f}",
                        "f1-score": "{:.2f}",
                        "support": "{:.0f}",
                    }
                ),
                width="stretch",
            )
            matrix = confusion_matrix(
                y_test_values,
                model_predictions,
                labels=list(range(len(class_names))),
            )
            matrix_frame = pd.DataFrame(
                matrix,
                index=[f"Actual · {name.title()}" for name in class_names],
                columns=[f"Predicted · {name.title()}" for name in class_names],
            )
            st.markdown("#### Confusion matrix")
            st.dataframe(
                matrix_frame.style.format("{:.0f}"),
                width="stretch",
            )

    st.divider()
    st.caption(
        "Dataset: Iris dataset bundled with scikit-learn · "
        "Educational demonstration; predictions are model estimates."
    )


if __name__ == "__main__":
    main()
