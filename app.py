import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    classification_report,
    roc_curve,
    auc,
)

# ==========================================
# PAGE CONFIG
# ==========================================
st.set_page_config(
    page_title="Breast Cancer SVM Classifier",
    page_icon="🩺",
    layout="wide",
)

# ==========================================
# DATA LOADING
# ==========================================
@st.cache_data
def load_data():
    df = pd.read_csv("data.csv")
    # Drop unnecessary columns (id, and any empty "Unnamed" columns)
    drop_cols = [c for c in df.columns if c == "id" or c.startswith("Unnamed")]
    df = df.drop(columns=drop_cols)
    df["diagnosis"] = df["diagnosis"].map({"M": 1, "B": 0})
    return df


@st.cache_resource
def train_model(df, kernel, C, test_size, random_state=42):
    X = df.drop("diagnosis", axis=1)
    y = df["diagnosis"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    model = SVC(kernel=kernel, C=C, probability=True, random_state=random_state)
    model.fit(X_train_scaled, y_train)

    y_pred = model.predict(X_test_scaled)
    y_proba = model.predict_proba(X_test_scaled)[:, 1]

    return {
        "model": model,
        "scaler": scaler,
        "X_train": X_train,
        "X_test": X_test,
        "y_train": y_train,
        "y_test": y_test,
        "y_pred": y_pred,
        "y_proba": y_proba,
        "feature_names": X.columns.tolist(),
    }


df = load_data()

# ==========================================
# SIDEBAR — CONTROLS
# ==========================================
st.sidebar.title("⚙️ Model Settings")

kernel = st.sidebar.selectbox("Kernel", ["linear", "rbf", "poly", "sigmoid"], index=0)
C = st.sidebar.slider("Regularization (C)", 0.01, 10.0, 1.0, step=0.01)
test_size = st.sidebar.slider("Test set size", 0.1, 0.4, 0.2, step=0.05)

st.sidebar.markdown("---")
st.sidebar.markdown(
    "Dataset: **Breast Cancer Wisconsin (Diagnostic)**\n\n"
    "Target: `diagnosis` — Malignant (M) vs Benign (B)"
)

results = train_model(df, kernel, C, test_size)
model = results["model"]
scaler = results["scaler"]
feature_names = results["feature_names"]

# ==========================================
# HEADER
# ==========================================
if os.path.exists("breast.png"):
    st.image("breast.png", width=150)

st.title("🩺 Breast Cancer Diagnosis — SVM Classifier")
st.caption(
    "Support Vector Machine classifier trained on the Breast Cancer Wisconsin "
    "(Diagnostic) dataset. Explore the data, review model performance, and try "
    "live predictions."
)

tab_overview, tab_eda, tab_performance, tab_predict = st.tabs(
    ["📋 Overview", "📊 Data Exploration", "🎯 Model Performance", "🔮 Predict"]
)

# ==========================================
# TAB 1 — OVERVIEW
# ==========================================
with tab_overview:
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Total samples", df.shape[0])
    col2.metric("Features", df.shape[1] - 1)
    col3.metric("Malignant cases", int((df["diagnosis"] == 1).sum()))
    col4.metric("Benign cases", int((df["diagnosis"] == 0).sum()))

    st.subheader("Sample of the data")
    st.dataframe(df.head(10), use_container_width=True)

    st.subheader("Class distribution")
    fig, ax = plt.subplots(figsize=(5, 3))
    counts = df["diagnosis"].map({0: "Benign", 1: "Malignant"}).value_counts()
    sns.barplot(x=counts.index, y=counts.values, palette=["#2ecc71", "#e74c3c"], ax=ax)
    ax.set_ylabel("Count")
    ax.set_xlabel("")
    st.pyplot(fig)

    with st.expander("ℹ️ Column summary / missing values"):
        info_df = pd.DataFrame(
            {
                "dtype": df.dtypes.astype(str),
                "missing values": df.isnull().sum(),
            }
        )
        st.dataframe(info_df, use_container_width=True)

# ==========================================
# TAB 2 — DATA EXPLORATION
# ==========================================
with tab_eda:
    st.subheader("Feature distributions")
    feature_choice = st.selectbox("Choose a feature", feature_names, index=0)

    fig, ax = plt.subplots(figsize=(7, 4))
    sns.histplot(
        data=df,
        x=feature_choice,
        hue=df["diagnosis"].map({0: "Benign", 1: "Malignant"}),
        kde=True,
        palette=["#2ecc71", "#e74c3c"],
        ax=ax,
    )
    st.pyplot(fig)

    st.subheader("Correlation heatmap")
    max_features = st.slider("Number of features to show (by correlation with diagnosis)", 5, 30, 10)
    corr_target = df.corr(numeric_only=True)["diagnosis"].abs().sort_values(ascending=False)
    top_features = corr_target.index[1 : max_features + 1].tolist()

    fig2, ax2 = plt.subplots(figsize=(9, 7))
    sns.heatmap(
        df[top_features + ["diagnosis"]].corr(),
        annot=True,
        fmt=".2f",
        cmap="coolwarm",
        ax=ax2,
    )
    st.pyplot(fig2)

# ==========================================
# TAB 3 — MODEL PERFORMANCE
# ==========================================
with tab_performance:
    y_test = results["y_test"]
    y_pred = results["y_pred"]
    y_proba = results["y_proba"]

    acc = accuracy_score(y_test, y_pred)

    col1, col2 = st.columns(2)
    col1.metric("Accuracy", f"{acc * 100:.2f}%")

    report_dict = classification_report(
        y_test, y_pred, target_names=["Benign", "Malignant"], output_dict=True
    )
    col2.metric("F1-score (Malignant)", f"{report_dict['Malignant']['f1-score']:.2f}")

    c1, c2 = st.columns(2)

    with c1:
        st.subheader("Confusion matrix")
        cm = confusion_matrix(y_test, y_pred)
        fig, ax = plt.subplots(figsize=(4.5, 4))
        sns.heatmap(
            cm,
            annot=True,
            fmt="d",
            cmap="Blues",
            xticklabels=["Benign", "Malignant"],
            yticklabels=["Benign", "Malignant"],
            ax=ax,
        )
        ax.set_xlabel("Predicted")
        ax.set_ylabel("Actual")
        st.pyplot(fig)

    with c2:
        st.subheader("ROC curve")
        fpr, tpr, _ = roc_curve(y_test, y_proba)
        roc_auc = auc(fpr, tpr)
        fig, ax = plt.subplots(figsize=(4.5, 4))
        ax.plot(fpr, tpr, label=f"AUC = {roc_auc:.3f}", color="#e74c3c")
        ax.plot([0, 1], [0, 1], linestyle="--", color="gray")
        ax.set_xlabel("False Positive Rate")
        ax.set_ylabel("True Positive Rate")
        ax.legend(loc="lower right")
        st.pyplot(fig)

    st.subheader("Classification report")
    report_df = pd.DataFrame(report_dict).transpose()
    st.dataframe(report_df.style.format("{:.3f}"), use_container_width=True)

    if kernel == "linear":
        st.subheader("Feature importance (linear kernel coefficients)")
        coef = pd.Series(model.coef_[0], index=feature_names).sort_values(key=abs, ascending=False)
        fig, ax = plt.subplots(figsize=(8, 8))
        coef.head(15).plot(kind="barh", ax=ax, color="#3498db")
        ax.invert_yaxis()
        ax.set_xlabel("Coefficient value")
        st.pyplot(fig)
    else:
        st.info("Feature importance chart is only available for the linear kernel.")

# ==========================================
# TAB 4 — PREDICT
# ==========================================
with tab_predict:
    st.subheader("Enter measurements for a new sample")
    st.caption(
        "Adjust the sliders (defaulted to dataset averages) and click **Predict** "
        "to classify the sample as Benign or Malignant."
    )

    input_mode = st.radio(
        "Input method", ["Use sliders", "Pick an existing sample"], horizontal=True
    )

    input_values = {}

    if input_mode == "Pick an existing sample":
        idx = st.number_input("Row index from dataset", 0, len(df) - 1, 0)
        sample_row = df.drop("diagnosis", axis=1).iloc[idx]
        actual_label = "Malignant" if df["diagnosis"].iloc[idx] == 1 else "Benign"
        st.write(f"Actual diagnosis for this row: **{actual_label}**")
        input_values = sample_row.to_dict()
    else:
        st.markdown("##### Mean values")
        mean_features = [f for f in feature_names if f.endswith("_mean")]
        cols = st.columns(3)
        for i, feat in enumerate(mean_features):
            col = cols[i % 3]
            input_values[feat] = col.slider(
                feat,
                float(df[feat].min()),
                float(df[feat].max()),
                float(df[feat].mean()),
            )

        with st.expander("Show standard-error (_se) and worst (_worst) features"):
            other_features = [f for f in feature_names if f not in mean_features]
            cols2 = st.columns(3)
            for i, feat in enumerate(other_features):
                col = cols2[i % 3]
                input_values[feat] = col.slider(
                    feat,
                    float(df[feat].min()),
                    float(df[feat].max()),
                    float(df[feat].mean()),
                )

    if st.button("🔍 Predict", type="primary"):
        input_df = pd.DataFrame([input_values])[feature_names]
        input_scaled = scaler.transform(input_df)
        pred = model.predict(input_scaled)[0]
        proba = model.predict_proba(input_scaled)[0]

        label = "Malignant" if pred == 1 else "Benign"
        confidence = proba[pred]

        if pred == 1:
            st.error(f"### Prediction: {label} ⚠️")
        else:
            st.success(f"### Prediction: {label} ✅")

        st.write(f"Confidence: **{confidence * 100:.1f}%**")

        proba_df = pd.DataFrame(
            {"Class": ["Benign", "Malignant"], "Probability": proba}
        )
        fig, ax = plt.subplots(figsize=(5, 2.5))
        sns.barplot(data=proba_df, x="Probability", y="Class", palette=["#2ecc71", "#e74c3c"], ax=ax)
        ax.set_xlim(0, 1)
        st.pyplot(fig)

st.markdown("---")
st.caption(
    "⚠️ This tool is for educational purposes only and is not a substitute for "
    "professional medical diagnosis."
)
