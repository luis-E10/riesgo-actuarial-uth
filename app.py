import os
from pathlib import Path

import pandas as pd
import streamlit as st
from openai import OpenAI, OpenAIError
from sklearn.cluster import KMeans
from sklearn.compose import ColumnTransformer
from sklearn.metrics import silhouette_score
from sklearn.model_selection import GridSearchCV, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.svm import SVC
from streamlit.errors import StreamlitSecretNotFoundError

BASE = Path(__file__).resolve().parent
NUMERICAS = ["age", "bmi", "children"]
CATEGORICAS = ["sex", "smoker", "region"]
COLUMNAS_SVM = NUMERICAS + CATEGORICAS
NIVELES = ["Bajo", "Medio", "Alto"]
SEMILLA = 42

st.set_page_config(page_title="Riesgo actuarial", layout="centered")
st.title("Predicción de riesgo actuarial")
st.caption("Luis Eduardo Sagastume Rodríguez · UTH · Computación en la Nube")


def preparar(columnas_numericas):
    return ColumnTransformer([
        ("numericas", StandardScaler(), columnas_numericas),
        ("categoricas", OneHotEncoder(handle_unknown="ignore"), CATEGORICAS),
    ])


@st.cache_resource
def entrenar():
    datos = pd.read_csv(BASE / "insurance.csv")

    kmeans = Pipeline([
        ("preparador", preparar(NUMERICAS + ["charges"])),
        ("modelo", KMeans(n_clusters=3, n_init=10, random_state=SEMILLA)),
    ])
    grupos = kmeans.fit_predict(datos)
    transformados = kmeans.named_steps["preparador"].transform(datos)
    silueta = silhouette_score(transformados, grupos)

    promedios = (
        datos.assign(cluster=grupos)
        .groupby("cluster")["charges"]
        .mean()
        .sort_values()
    )
    mapa_riesgo = dict(zip(promedios.index, NIVELES))

    x_train, x_test, cargos_train, cargos_test = train_test_split(
        datos[COLUMNAS_SVM],
        datos["charges"],
        test_size=0.25,
        random_state=SEMILLA,
    )

    # Los cortes se calculan con los cargos del conjunto de entrenamiento.
    y_train, cortes = pd.qcut(cargos_train, q=3, labels=NIVELES, retbins=True)
    cortes[0] = float("-inf")
    cortes[-1] = float("inf")
    y_test = pd.cut(cargos_test, bins=cortes, labels=NIVELES)

    svm = Pipeline([
        ("preparador", preparar(NUMERICAS)),
        ("modelo", SVC()),
    ])
    rejilla = [
        {
            "modelo__kernel": ["linear"],
            "modelo__C": [0.1, 1, 10],
        },
        {
            "modelo__kernel": ["rbf", "sigmoid"],
            "modelo__C": [0.1, 1, 10],
            "modelo__gamma": ["scale", "auto"],
        },
        {
            "modelo__kernel": ["poly"],
            "modelo__C": [0.1, 1, 10],
            "modelo__gamma": ["scale", "auto"],
            "modelo__degree": [2, 3],
        },
    ]

    busqueda = GridSearchCV(svm, rejilla, cv=4, scoring="accuracy")
    busqueda.fit(x_train, y_train)
    evaluacion = {
        "silueta": silueta,
        "exactitud": busqueda.score(x_test, y_test),
        "kernel": busqueda.best_params_["modelo__kernel"],
    }
    return datos, kmeans, mapa_riesgo, busqueda.best_estimator_, evaluacion


def clave_groq():
    clave = os.getenv("GROQ_API_KEY", "").strip()
    if clave:
        return clave
    try:
        return st.secrets.get("GROQ_API_KEY", "").strip()
    except StreamlitSecretNotFoundError:
        return ""


def explicar_resultado(clave, cluster, riesgo, costo):
    cliente = OpenAI(
        api_key=clave,
        base_url="https://api.groq.com/openai/v1",
        timeout=20.0,
        max_retries=1,
    )
    respuesta = cliente.chat.completions.create(
        model="openai/gpt-oss-20b",
        messages=[
            {
                "role": "system",
                "content": (
                    "Responde en español para una práctica universitaria. "
                    "Explica brevemente ambos resultados y da exactamente tres "
                    "recomendaciones para interpretarlos o verificar los datos. "
                    "Evita diagnósticos, recomendaciones de pólizas y "
                    "afirmaciones sobre probabilidades de siniestros."
                ),
            },
            {
                "role": "user",
                "content": (
                    f"K-means asignó el clúster {cluster} con riesgo {riesgo} "
                    f"usando los cargos ingresados. SVM estimó el nivel de "
                    f"costo {costo} sin usar los cargos."
                ),
            },
        ],
        max_completion_tokens=1500,
    )
    return respuesta.choices[0].message.content


with st.spinner("Preparando los modelos…"):
    datos, kmeans, mapa_riesgo, svm, evaluacion = entrenar()

with st.form("perfil"):
    izquierda, derecha = st.columns(2)

    edad = izquierda.number_input("Edad", 18, 100, 35)
    sexo = derecha.selectbox("Sexo", sorted(datos["sex"].unique()))

    imc = izquierda.number_input("IMC", 10.0, 60.0, 28.0)
    hijos = derecha.number_input("Hijos", 0, 10, 1)

    fumador = izquierda.selectbox("Fumador", sorted(datos["smoker"].unique()))
    region = derecha.selectbox("Región", sorted(datos["region"].unique()))

    cargos = st.number_input("Cargos médicos estimados", 0.0, 100000.0, 12000.0)
    evaluar = st.form_submit_button("Evaluar")

if evaluar:
    perfil = pd.DataFrame([{
        "age": edad,
        "sex": sexo,
        "bmi": imc,
        "children": hijos,
        "smoker": fumador,
        "region": region,
        "charges": cargos,
    }])

    cluster = int(kmeans.predict(perfil)[0])
    riesgo = mapa_riesgo[cluster]
    costo = svm.predict(perfil[COLUMNAS_SVM])[0]

    st.subheader(f"Riesgo actuarial (K-means): {riesgo}")
    st.write(f"Clúster asignado: {cluster}")
    st.write(f"Nivel de costo estimado (SVM): {costo}")
    st.caption(
        "Demostración académica. K-means usa los cargos ingresados. "
        "SVM estima el nivel de costo a partir de los demás campos."
    )

    clave = clave_groq()
    if clave:
        try:
            with st.spinner("Generando explicación con Groq…"):
                explicacion = explicar_resultado(clave, cluster, riesgo, costo)
            if explicacion:
                st.info(explicacion)
            else:
                st.warning("Groq devolvió una respuesta vacía. Vuelve a evaluar.")
        except OpenAIError:
            st.warning("Groq no pudo responder. Revisa la clave y vuelve a evaluar.")
    else:
        st.info("Configura GROQ_API_KEY en Secrets para activar la explicación de Groq.")

with st.expander("Evaluación de los modelos"):
    st.write(f"Coeficiente de silueta de K-means: {evaluacion['silueta']:.3f}")
    st.write(f"Mejor kernel de SVM: {evaluacion['kernel']}")
    st.write(f"Exactitud de SVM en prueba: {evaluacion['exactitud']:.1%}")

st.divider()
st.subheader("Vista rápida de la base principal")
st.dataframe(datos.head(10), hide_index=True)
