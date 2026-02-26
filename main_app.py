import io
import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt
import plotly.express as px

from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score, learning_curve
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    classification_report,
)

from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression


# -----------------------------
# Helpers
# -----------------------------
def get_data():
    iris = load_iris(as_frame=True)
    X = iris.data.copy()
    y = iris.target.copy()
    target_names = iris.target_names
    feature_names = iris.feature_names
    df = iris.frame.copy()
    df["target_name"] = df["target"].map({i: n for i, n in enumerate(target_names)})
    return X, y, df, feature_names, target_names


def build_model(model_name: str, params: dict, use_scaler: bool):
    if model_name == "KNN":
        clf = KNeighborsClassifier(
            n_neighbors=params["n_neighbors"],
            weights=params["weights"],
            p=params["p"],
        )
    elif model_name == "SVM (RBF)":
        clf = SVC(
            C=params["C"],
            gamma=params["gamma"],
            probability=True,
            random_state=params["random_state"],
        )
    elif model_name == "Random Forest":
        clf = RandomForestClassifier(
            n_estimators=params["n_estimators"],
            max_depth=params["max_depth"],
            min_samples_split=params["min_samples_split"],
            random_state=params["random_state"],
        )
    elif model_name == "Logistic Regression":
        clf = LogisticRegression(
            C=params["C"],
            max_iter=params["max_iter"],
            solver="lbfgs",
            multi_class="auto",
            random_state=params["random_state"],
        )
    else:
        raise ValueError("Modelo no soportado")

    if use_scaler:
        return Pipeline([("scaler", StandardScaler()), ("model", clf)])
    return Pipeline([("model", clf)])


def plot_confusion(cm, class_names):
    fig, ax = plt.subplots(figsize=(5, 4))
    im = ax.imshow(cm)
    ax.set_title("Matriz de Confusión")
    ax.set_xlabel("Predicción")
    ax.set_ylabel("Real")
    ax.set_xticks(range(len(class_names)))
    ax.set_yticks(range(len(class_names)))
    ax.set_xticklabels(class_names, rotation=45, ha="right")
    ax.set_yticklabels(class_names)

    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, cm[i, j], ha="center", va="center")

    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    return fig


def plot_learning_curve(estimator, X, y, cv_splits=5, train_sizes=np.linspace(0.2, 1.0, 5)):
    cv = StratifiedKFold(n_splits=cv_splits, shuffle=True, random_state=42)
    sizes, train_scores, val_scores = learning_curve(
        estimator, X, y, cv=cv, train_sizes=train_sizes, scoring="accuracy"
    )
    train_mean = train_scores.mean(axis=1)
    val_mean = val_scores.mean(axis=1)

    df = pd.DataFrame({
        "train_size": sizes,
        "train_accuracy": train_mean,
        "val_accuracy": val_mean
    })

    fig = px.line(
        df,
        x="train_size",
        y=["train_accuracy", "val_accuracy"],
        markers=True,
        title="Curva de Aprendizaje (Accuracy)"
    )
    fig.update_layout(yaxis_title="Accuracy", xaxis_title="Tamaño del conjunto de entrenamiento")
    return fig


def parse_uploaded_csv(uploaded_file, feature_names):
    try:
        content = uploaded_file.read()
        df = pd.read_csv(io.BytesIO(content))
        # Acepta columnas exactas o versiones amigables
        expected = list(feature_names)
        friendly_map = {
            "sepal_length": expected[0],
            "sepal_width": expected[1],
            "petal_length": expected[2],
            "petal_width": expected[3],
        }
        df = df.rename(columns=friendly_map)

        missing = [c for c in expected if c not in df.columns]
        if missing:
            return None, f"Faltan columnas: {missing}. Se requieren: {expected} (o sepal_length/sepal_width/petal_length/petal_width)."

        X_batch = df[expected].copy()
        # Forzar numeric
        for c in expected:
            X_batch[c] = pd.to_numeric(X_batch[c], errors="coerce")
        if X_batch.isna().any().any():
            return None, "Hay valores no numéricos o vacíos en el CSV. Corrige y vuelve a intentar."

        return X_batch, None
    except Exception as e:
        return None, f"No pude leer el CSV: {e}"


# -----------------------------
# App
# -----------------------------
st.set_page_config(page_title="IRIS Classifier | Streamlit", layout="wide")

st.title("🌸 Clasificador IRIS (Streamlit) — dinámico, pedagógico y con validación de entradas")

X, y, df, feature_names, target_names = get_data()

with st.expander("📘 ¿Qué hace esta app? (pedagógico)", expanded=True):
    st.markdown(
        """
1) Carga el dataset **IRIS** (150 muestras, 4 variables, 3 clases).  
2) Te deja escoger un **modelo** y **ajustar hiperparámetros**.  
3) Entrena con **train/test split**, evalúa y muestra **gráficas de desempeño**.  
4) Incluye una interfaz para **probar entradas** y ver la **predicción** (manual o por CSV).  
"""
    )

# -----------------------------
# Sidebar: Config
# -----------------------------
st.sidebar.header("⚙️ Configuración")

model_name = st.sidebar.selectbox(
    "Modelo",
    ["KNN", "SVM (RBF)", "Random Forest", "Logistic Regression"],
)

test_size = st.sidebar.slider("Tamaño de test", min_value=0.1, max_value=0.5, value=0.2, step=0.05)
random_state = st.sidebar.number_input("Random State", min_value=0, max_value=9999, value=42, step=1)

use_scaler = st.sidebar.checkbox(
    "Estandarizar variables (recomendado para KNN/SVM/LogReg)",
    value=(model_name != "Random Forest"),
)

st.sidebar.subheader("🔧 Hiperparámetros")

params = {"random_state": random_state}

if model_name == "KNN":
    params["n_neighbors"] = st.sidebar.slider("k (n_neighbors)", 1, 30, 5, 1)
    params["weights"] = st.sidebar.selectbox("weights", ["uniform", "distance"])
    params["p"] = st.sidebar.selectbox("distancia Minkowski p", [1, 2])  # 1=Manhattan, 2=Euclidiana

elif model_name == "SVM (RBF)":
    params["C"] = st.sidebar.slider("C", 0.1, 20.0, 2.0, 0.1)
    params["gamma"] = st.sidebar.selectbox("gamma", ["scale", "auto"])

elif model_name == "Random Forest":
    params["n_estimators"] = st.sidebar.slider("n_estimators", 50, 500, 200, 10)
    params["max_depth"] = st.sidebar.selectbox("max_depth", [None, 2, 3, 4, 5, 6, 8, 10])
    params["min_samples_split"] = st.sidebar.slider("min_samples_split", 2, 10, 2, 1)

elif model_name == "Logistic Regression":
    params["C"] = st.sidebar.slider("C (regularización inversa)", 0.1, 20.0, 1.0, 0.1)
    params["max_iter"] = st.sidebar.slider("max_iter", 100, 2000, 500, 50)

# -----------------------------
# Main layout
# -----------------------------
col_left, col_right = st.columns([1.1, 0.9], gap="large")

with col_left:
    st.subheader("🧾 Dataset IRIS (vista rápida)")
    st.dataframe(df.head(10), use_container_width=True)

    st.markdown("### 📊 Visualización exploratoria")
    tab1, tab2 = st.tabs(["Scatter (2D)", "Distribuciones"])

    with tab1:
        x_axis = st.selectbox("Eje X", feature_names, index=2)
        y_axis = st.selectbox("Eje Y", feature_names, index=3)
        fig = px.scatter(
            df,
            x=x_axis,
            y=y_axis,
            color="target_name",
            title=f"Scatter: {x_axis} vs {y_axis}",
            symbol="target_name",
        )
        st.plotly_chart(fig, use_container_width=True)

    with tab2:
        feat = st.selectbox("Variable", feature_names, index=2, key="hist_feat")
        fig = px.histogram(
            df,
            x=feat,
            color="target_name",
            barmode="overlay",
            nbins=20,
            title=f"Distribución: {feat}",
        )
        st.plotly_chart(fig, use_container_width=True)

with col_right:
    st.subheader("🏋️ Entrenamiento y evaluación")

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=float(test_size), random_state=int(random_state), stratify=y
    )

    model = build_model(model_name, params, use_scaler=use_scaler)

    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)

    acc = accuracy_score(y_test, y_pred)
    st.metric("Accuracy (test)", f"{acc:.3f}")

    cm = confusion_matrix(y_test, y_pred)
    st.pyplot(plot_confusion(cm, target_names), clear_figure=True)

    with st.expander("📄 Classification report (detalle)", expanded=False):
        st.text(classification_report(y_test, y_pred, target_names=target_names))

    st.markdown("### ✅ Validación cruzada (Cross-Validation)")
    cv_folds = st.slider("CV folds", 3, 10, 5, 1)
    cv = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=42)
    cv_scores = cross_val_score(model, X, y, cv=cv, scoring="accuracy")
    st.write(f"Accuracy CV (media ± std): **{cv_scores.mean():.3f} ± {cv_scores.std():.3f}**")

    cv_df = pd.DataFrame({"fold": np.arange(1, len(cv_scores) + 1), "accuracy": cv_scores})
    st.plotly_chart(px.bar(cv_df, x="fold", y="accuracy", title="Accuracy por fold"), use_container_width=True)

    st.markdown("### 📈 Curva de aprendizaje")
    st.plotly_chart(plot_learning_curve(model, X, y, cv_splits=cv_folds), use_container_width=True)

    if model_name == "Random Forest":
        st.markdown("### 🌲 Importancia de variables (Random Forest)")
        rf = model.named_steps["model"]
        importances = pd.DataFrame({
            "feature": feature_names,
            "importance": rf.feature_importances_
        }).sort_values("importance", ascending=False)
        st.plotly_chart(px.bar(importances, x="feature", y="importance", title="Feature importance"), use_container_width=True)

# -----------------------------
# Prediction interface
# -----------------------------
st.divider()
st.subheader("🔎 Validar entrada → predicción")

tabs = st.tabs(["🧍 Predicción manual", "📁 Predicción por CSV (batch)"])

with tabs[0]:
    st.markdown("Ingresa valores (cm) y presiona **Predecir**.")
    c1, c2, c3, c4 = st.columns(4)

    with c1:
        sepal_length = st.number_input("sepal length (cm)", value=5.8, step=0.1)
    with c2:
        sepal_width = st.number_input("sepal width (cm)", value=3.0, step=0.1)
    with c3:
        petal_length = st.number_input("petal length (cm)", value=4.0, step=0.1)
    with c4:
        petal_width = st.number_input("petal width (cm)", value=1.2, step=0.1)

    input_df = pd.DataFrame([{
        feature_names[0]: sepal_length,
        feature_names[1]: sepal_width,
        feature_names[2]: petal_length,
        feature_names[3]: petal_width,
    }])

    if st.button("Predecir", type="primary"):
        pred = model.predict(input_df)[0]
        proba = None
        if hasattr(model, "predict_proba"):
            try:
                proba = model.predict_proba(input_df)[0]
            except Exception:
                proba = None

        st.success(f"✅ Predicción: **{target_names[pred]}**")

        if proba is not None:
            prob_df = pd.DataFrame({"clase": target_names, "probabilidad": proba}).sort_values("probabilidad", ascending=False)
            st.plotly_chart(px.bar(prob_df, x="clase", y="probabilidad", title="Probabilidades por clase"), use_container_width=True)

with tabs[1]:
    st.markdown(
        f"""
Sube un CSV con estas columnas (exactas) o nombres amigables:

- Requeridas: **{feature_names}**
- Alternativas aceptadas: `sepal_length, sepal_width, petal_length, petal_width`
"""
    )
    up = st.file_uploader("Subir CSV", type=["csv"])

    if up is not None:
        X_batch, err = parse_uploaded_csv(up, feature_names)
        if err:
            st.error(err)
        else:
            preds = model.predict(X_batch)
            out = X_batch.copy()
            out["pred_class_id"] = preds
            out["pred_class_name"] = [target_names[i] for i in preds]

            if hasattr(model, "predict_proba"):
                try:
                    probas = model.predict_proba(X_batch)
                    for i, name in enumerate(target_names):
                        out[f"proba_{name}"] = probas[:, i]
                except Exception:
                    pass

            st.success("✅ Predicciones generadas")
            st.dataframe(out, use_container_width=True)

            csv_bytes = out.to_csv(index=False).encode("utf-8")
            st.download_button(
                "Descargar resultados (CSV)",
                data=csv_bytes,
                file_name="iris_predictions.csv",
                mime="text/csv",
            )

st.caption("Hecho con Streamlit + scikit-learn. Dataset: IRIS (sklearn.datasets).")
