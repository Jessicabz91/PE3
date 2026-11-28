import joblib
import numpy as np
import pandas as pd
import streamlit as st
from pathlib import Path

st.set_page_config(page_title="Preeclampsia | Prototipo", page_icon="🩺")
st.title("Prototipo de predicción de preeclampsia")
st.caption("Versión experimental 0.1 | Investigación. No apto para decisiones clínicas.")

RUTA = Path(__file__).with_name("random_forest_preeclampsia.joblib")
if not RUTA.exists():
    st.error("Falta random_forest_preeclampsia.joblib. Exporta el modelo desde Colab y colócalo junto a app.py.")
    st.stop()

@st.cache_resource
def cargar_modelo():
    return joblib.load(RUTA)  # Cargar solo archivos propios y de confianza

paquete = cargar_modelo()
modelo = paquete["modelo"]
variables = paquete["variables"]

nombres = {
    "emb35exp": "Edad materna ≥35 años",
    "DM Familiares": "Antecedentes familiares de diabetes",
    "HA en familiares": "Antecedentes familiares de hipertensión",
    "Hipertensión arterial crónica": "Hipertensión arterial crónica",
    "Diabetes mellitus": "Diabetes mellitus",
    "alergias": "Alergias",
    "IVU": "Infección de vías urinarias (IVU)",
    "Antecedente de preeclampsia": "Antecedente de preeclampsia",
}

st.info("Usa únicamente datos ficticios para esta demostración. La temporalidad y validez clínica de las variables aún deben revisarse.")

with st.form("paciente"):
    valores = {}
    for variable in variables:
        respuesta = st.selectbox(nombres.get(variable, variable), ["No (0)", "Sí (1)", "No disponible"], key=variable)
        valores[variable] = {"No (0)": 0, "Sí (1)": 1, "No disponible": np.nan}[respuesta]
    enviar = st.form_submit_button("Evaluar modelo experimental")

if enviar:
    entrada = pd.DataFrame([valores], columns=variables)
    clases = list(modelo.classes_)
    if 1 not in clases:
        st.error("El modelo exportado no contiene la clase positiva codificada como 1.")
    else:
        prob = float(modelo.predict_proba(entrada)[0, clases.index(1)])
        st.metric("Puntuación estimada para la clase preeclampsia", f"{prob:.1%}")
        st.warning("Esta puntuación no es una probabilidad clínica validada ni un diagnóstico. No utilizar para atención médica.")
