"""PREMIA-ML — Interfaz de demostración para un Random Forest retrospectivo.

No reentrena ni altera el modelo. No utilizar para decisiones clínicas.
"""
from __future__ import annotations

from html import escape
from io import BytesIO
from pathlib import Path

import joblib
from selector_lasso_pe import SelectorLassoPE
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st


st.set_page_config(
    page_title="PREMIA-ML | Evaluación prenatal",
    page_icon=None,
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---- Estilo visual: sin imágenes de personas, muñecos o iconos decorativos ----
st.markdown(
    """
    <style>
    :root {color-scheme: light;}
    .stApp {background: #f6f9fa; color: #173747;}
    .block-container {max-width: 1500px; padding-top: 1.3rem; padding-bottom: 2.5rem;}
    header[data-testid="stHeader"] {background: rgba(246,249,250,.95);}
    [data-testid="stSidebar"] {background: #103d50;}
    [data-testid="stSidebar"] * {color: #f5fbfc !important;}
    [data-testid="stSidebar"] [data-baseweb="radio"] label {padding: .40rem .5rem;}
    [data-testid="stSidebar"] hr {border-color: #3d6474;}
    h1,h2,h3 {color: #123c50;}
    .brand {font-weight: 850; letter-spacing: -.045em; font-size: 1.9rem; color: #ffffff;}
    .brand-sub {font-size: .84rem; color: #b6d6dd; line-height: 1.5;}
    .topline {border-bottom: 2px solid #cfe4e8; padding-bottom: 17px; margin-bottom: 20px;}
    .eyebrow {font-size: .72rem; font-weight: 700; letter-spacing: .10em; color: #07818c;}
    .headline {font-size: clamp(1.65rem,2.6vw,2.45rem); font-weight: 770; color: #103b51; line-height: 1.1; margin: 5px 0 6px;}
    .subtitle {font-size: .96rem; color: #55727e; margin: 0;}
    .section-head {font-weight: 750; font-size: 1.16rem; margin-bottom: 4px; color:#153b50;}
    .section-note {font-size: .85rem; margin-bottom: 14px; color:#68808b;}
    .group-title {font-size: .78rem; font-weight:750; color: #0f5967; letter-spacing:.055em;
                  text-transform:uppercase; padding: 12px 0 6px; margin-top: 7px; border-bottom:1px solid #e2eaed;}
    .field-label {font-size: .88rem; color:#254656; line-height:1.4;}
    [data-testid="stForm"] {border:1px solid #dae6e9; border-radius: 15px; padding: 17px 17px 13px;
                              background:white; box-shadow:0 4px 18px rgba(21,64,79,.035);}
    [data-testid="stVerticalBlockBorderWrapper"] > div {border-color: #dae6e9 !important;}
    .stButton button[kind="primary"], [data-testid="stFormSubmitButton"] button {
        background:#0a7580; border:1px solid #0a7580; color:white; border-radius:9px; font-weight:750;
    }
    .stButton button[kind="primary"]:hover, [data-testid="stFormSubmitButton"] button:hover {
        background:#095968; color:white; border-color:#095968;
    }
    .result-panel {background:white; border:1px solid #dae6e9; border-radius:15px;
                    padding:22px; box-shadow:0 4px 18px rgba(21,64,79,.035);}
    .result-label {font-weight:750; font-size:1.15rem; color:#153b50; margin-bottom: 12px;}
    .score-layout {display:flex; gap:22px; align-items:center; flex-wrap:wrap;}
    .score-ring {height:190px; width:190px; flex:0 0 190px; border-radius:50%; padding:13px;
       background:conic-gradient(#0a7f89 0deg, #0a7f89 var(--angle), #dfebee var(--angle), #dfebee 360deg);}
    .score-inner {background:white; border-radius:50%; height:100%; display:flex; justify-content:center;
                  align-items:center; flex-direction:column; text-align:center;}
    .score-number {font-weight:790; color:#123c50; font-size:2.2rem; letter-spacing:-.05em;}
    .score-caption {color:#617b87; font-size:.75rem; max-width:120px; line-height:1.3;}
    .result-detail {flex:1; min-width:210px;}
    .result-kicker {text-transform:uppercase; font-size:.74rem; letter-spacing:.08em; font-weight:700; color:#6f8590;}
    .class-line {font-size:1.27rem; font-weight:780; color:#153b50; line-height:1.25; margin:10px 0;}
    .small-print {color:#66818c; font-size:.82rem; line-height:1.5;}
    .status-chip {display:inline-block; background:#e5f4f5; color:#106b73; border-radius:6px;
                  font-weight:750; font-size:.73rem; padding:5px 9px; margin:0 0 10px;}
    .empty-note {color:#708995; font-size: .93rem; min-height:235px; display:flex; align-items:center;}
    .footer-note {border-top:1px solid #dce8eb; margin-top:26px; padding-top:12px;
                  font-size:.78rem; color:#708995;}
    @media (max-width: 900px) {
      .score-ring {width:160px; height:160px; flex-basis:160px;}
      .result-panel {padding:16px;}
    }
    </style>
    """,
    unsafe_allow_html=True,
)


RUTA_MODELO = Path(__file__).with_name("modelo_PE_LASSO_RF.joblib")

@st.cache_resource(show_spinner=False)
def cargar_paquete():
    # Cargar únicamente el .joblib propio y confiable exportado desde Colab.
    return joblib.load(RUTA_MODELO)

if not RUTA_MODELO.exists():
    st.error("No se encontró modelo_PE_LASSO_RF.joblib junto a app.py.")
    st.stop()

try:
    paquete = cargar_paquete()
    modelo = paquete["pipeline"]
    variables = list(paquete["columnas"])
    umbral = float(paquete["umbral"])
    clases = list(modelo.classes_)
    indice_positivo = clases.index(1)
except Exception as exc:
    st.error("No se pudo cargar el Random Forest. Verifica Python 3.11 y scikit-learn 1.6.1.")
    st.exception(exc)
    st.stop()

NOMBRES = {
    "Edad materna": "Edad materna (años)",
    "Nuliparidad": "Nuliparidad (sin partos previos)",
    "Antecedente de preeclampsia": "Antecedente de preeclampsia",
    "Hipertensión arterial crónica": "Hipertensión arterial crónica",
    "Diabetes mellitus": "Diabetes mellitus",
    "Fam_HTA_01": "Antecedentes familiares de hipertensión",
    "Fam_DM_01": "Antecedentes familiares de diabetes",
}
GRUPOS = [
    ("Características maternas", ["Edad materna", "Hipertensión arterial crónica", "Diabetes mellitus"]),
    ("Antecedentes obstétricos", ["Nuliparidad", "Antecedente de preeclampsia"]),
    ("Antecedentes familiares", ["Fam_HTA_01", "Fam_DM_01"]),
]

OPCIONES = ["Sí", "No", "No disponible"]
CODIGOS = {"Sí": 1, "No": 0, "No disponible": np.nan}

if "ultima_evaluacion" not in st.session_state:
    st.session_state["ultima_evaluacion"] = None


def nueva_evaluacion():
    st.session_state["ultima_evaluacion"] = None
    for i in range(len(variables)):
        st.session_state.pop(f"campo_{i}", None)


@st.cache_resource(show_spinner=False)
def obtener_explicador():
    import shap
    clasificador = modelo.named_steps["rf"]
    return shap.TreeExplainer(clasificador, feature_perturbation="tree_path_dependent")


def calcular_shap(entrada: pd.DataFrame, puntuacion: float):
    x_preparada = modelo[:-1].transform(entrada)
    explicador = obtener_explicador()
    salidas = explicador.shap_values(x_preparada)
    if isinstance(salidas, list):
        contribuciones = np.asarray(salidas[indice_positivo])[0]
    else:
        matriz = np.asarray(salidas)
        if matriz.ndim == 3:
            contribuciones = matriz[0, :, indice_positivo]
        elif matriz.ndim == 2:
            contribuciones = matriz[0]
        else:
            raise ValueError(f"Formato SHAP inesperado: {matriz.shape}")
    bases = np.atleast_1d(explicador.expected_value)
    base = float(bases[indice_positivo] if len(bases) > 1 else bases[0])
    contribuciones = np.asarray(contribuciones, dtype=float)
    if not np.isclose(base + contribuciones.sum(), puntuacion, atol=0.005):
        raise ValueError("La suma SHAP no coincide con la predicción. Revisar compatibilidad de versiones.")
    return base, contribuciones


def crear_informe_pdf(resultado: dict) -> bytes:
    """Crea un PDF simple en memoria sin guardar información en el servidor."""
    from reportlab.pdfgen import canvas
    from reportlab.lib.colors import HexColor
    from reportlab.lib.pagesizes import A4
    buf = BytesIO()
    pdf = canvas.Canvas(buf, pagesize=A4)
    w, h = A4
    pdf.setTitle("PREMIA-ML - Resultado experimental")
    pdf.setFillColor(HexColor("#123c50"))
    pdf.setFont("Helvetica-Bold", 19)
    pdf.drawString(44, h - 58, "PREMIA-ML")
    pdf.setFont("Helvetica", 10)
    pdf.drawString(44, h - 79, "Evaluacion prenatal - Prototipo de investigacion")
    pdf.setStrokeColor(HexColor("#0a7f89"))
    pdf.line(44, h - 93, w - 44, h - 93)
    pdf.setFont("Helvetica-Bold", 13)
    pdf.drawString(44, h - 128, "Resultado del modelo")
    pdf.setFont("Helvetica-Bold", 25)
    pdf.drawString(44, h - 163, f"{resultado['prob']:.1%}")
    pdf.setFont("Helvetica", 10)
    pdf.drawString(44, h - 181, "Puntuacion predictiva para la clase preeclampsia")
    pdf.drawString(44, h - 201, f"Clasificacion del modelo (umbral {umbral:.2f}): " +
                   ("Clase 1 - Preeclampsia" if resultado["clase"] == 1 else "Clase 0 - Control"))
    pdf.setFont("Helvetica-Bold", 12)
    pdf.drawString(44, h - 238, "Valores introducidos")
    y = h - 260
    pdf.setFont("Helvetica", 9)
    for var in variables:
        valor = resultado["respuestas"][var]
        etiqueta = NOMBRES.get(var, var).replace("≥", ">=")
        pdf.drawString(44, y, f"{etiqueta}: {valor}")
        y -= 19
    pdf.setFont("Helvetica-Oblique", 9)
    pdf.setFillColor(HexColor("#667b84"))
    pdf.drawString(44, y - 30, "Solo demostracion con casos ficticios. No es un diagnostico ni un riesgo clinico validado.")
    pdf.drawString(44, y - 45, "No utilizar para decisiones medicas.")
    pdf.save()
    return buf.getvalue()


# ---- Barra lateral ----
with st.sidebar:
    st.markdown('<div class="brand">PREMIA-ML</div>', unsafe_allow_html=True)
    st.markdown('<div class="brand-sub">Predicción temprana de preeclampsia<br>LASSO + Random Forest</div>', unsafe_allow_html=True)
    st.divider()
    pagina = st.radio(
        "Secciones",
        ["Evaluación", "Información del modelo", "Guía de uso"],
        label_visibility="collapsed",
    )
    st.divider()
    st.markdown('<div class="brand-sub">Propuesta 2B<br>Investigación doctoral · IPN</div>', unsafe_allow_html=True)

st.markdown(
    """
    <div class="topline">
      <div class="eyebrow">INVESTIGACIÓN DOCTORAL · BIOTECNOLOGÍA</div>
      <div class="headline">Predicción temprana de preeclampsia</div>
      <p class="subtitle">PREMIA-ML · LASSO + Random Forest · Características clínicas maternas</p>
    </div>
    """, unsafe_allow_html=True,
)

if pagina == "Información del modelo":
    st.subheader("Información del modelo")
    st.write("El sistema utiliza el Random Forest retrospectivo que se entrenó en Google Colab. El archivo guardado incluye el preprocesamiento y el clasificador.")
    a, b, c = st.columns(3)
    a.metric("Árboles", str(modelo.named_steps["rf"].n_estimators))
    b.metric("Variables de entrada", f"{len(variables)}")
    c.metric("Umbral técnico", f"{umbral:.2f}")
    d, e, f = st.columns(3)
    d.metric("AUC ROC · prueba", f"{paquete['AUC_prueba']:.2%}")
    e.metric("Sensibilidad", f"{paquete['sensibilidad']:.2%}")
    f.metric("Especificidad", f"{paquete['especificidad']:.2%}")
    st.caption("Resultados del conjunto de prueba guardados en el modelo; no son validación externa.")
    st.markdown("**Flujo de datos:** respuestas → imputación por mediana → estandarización → selección LASSO → Random Forest → puntuación de la clase 1.")
    with st.expander("Limitaciones de investigación", expanded=False):
        st.write("El modelo todavía requiere revisión de temporalidad de predictores, evaluación de calibración, refinamiento metodológico y validación independiente. Su puntuación no equivale a riesgo clínico individual validado.")
        st.write(f"El umbral {umbral:.2f} es el punto de corte de investigación guardado en el modelo.")

elif pagina == "Guía de uso":
    st.subheader("Guía de uso")
    st.write("Introduce la edad en años y selecciona Sí, No o No disponible para los antecedentes. Presiona Evaluar paciente para calcular la puntuación del Random Forest y consultar la explicación SHAP opcional.")
    st.write("No disponible se imputa según la mediana observada durante el entrenamiento. No representa una tercera categoría clínica.")
    st.write("La opción Nueva evaluación borra las respuestas anteriores. Para esta demostración utiliza únicamente casos ficticios, sin datos identificables de pacientes.")

else:
    panel_izq, panel_der = st.columns([1.04, 1.05], gap="large", vertical_alignment="top")
    with panel_izq:
        st.markdown('<div class="section-head">Datos clínicos de la paciente</div>', unsafe_allow_html=True)
        st.markdown('<div class="section-note">Completa las siete variables del modelo para realizar la evaluación.</div>', unsafe_allow_html=True)
        with st.form("formulario_clinico"):
            respuestas = {}
            vistas = {}
            usadas = set()
            for nombre_grupo, lista_grupo in GRUPOS:
                presentes = [v for v in lista_grupo if v in variables]
                if not presentes:
                    continue
                st.markdown(f'<div class="group-title">{escape(nombre_grupo)}</div>', unsafe_allow_html=True)
                for variable in presentes:
                    i = variables.index(variable)
                    usadas.add(variable)
                    c1, c2 = st.columns([1.15, 1.0], vertical_alignment="center", gap="small")
                    with c1:
                        st.markdown(f'<span class="field-label">{escape(NOMBRES.get(variable, variable))}</span>', unsafe_allow_html=True)
                    with c2:
                        if variable == "Edad materna":
                            respuesta = st.number_input(
                                "Edad materna", min_value=10, max_value=60,
                                value=None, step=1, placeholder="Años",
                                key=f"campo_{i}", label_visibility="collapsed")
                        else:
                            respuesta = st.selectbox(
                                f"Respuesta: {NOMBRES.get(variable, variable)}",
                                OPCIONES, index=None, placeholder="Seleccionar...",
                                key=f"campo_{i}", label_visibility="collapsed")
                    vistas[variable] = respuesta
                    respuestas[variable] = respuesta if variable == "Edad materna" else CODIGOS.get(respuesta, np.nan)
            for variable in variables:
                if variable not in usadas:
                    st.warning(f"Variable sin grupo: {variable}")
                    respuesta = st.selectbox(variable, OPCIONES, index=None, key=f"campo_{variables.index(variable)}")
                    vistas[variable] = respuesta
                    respuestas[variable] = CODIGOS.get(respuesta, np.nan)
            enviar = st.form_submit_button("Evaluar paciente", use_container_width=True, type="primary")
        if enviar:
            st.session_state["ultima_evaluacion"] = None
            incompletas = [NOMBRES.get(v, v) for v in variables if vistas.get(v) is None]
            if incompletas:
                st.warning("Introduce la edad y selecciona una respuesta para cada antecedente.")
            else:
                entrada = pd.DataFrame([[respuestas[v] for v in variables]], columns=variables)
                try:
                    prob = float(modelo.predict_proba(entrada)[0, indice_positivo])
                    st.session_state["ultima_evaluacion"] = {
                        "prob": prob,
                        "clase": int(prob >= umbral),
                        "respuestas": dict(vistas),
                        "valores": dict(respuestas),
                    }
                except Exception as exc:
                    st.error("No se pudo calcular la puntuación. Revisa que las variables coincidan con el modelo.")
                    st.exception(exc)

    with panel_der:
        resultado = st.session_state["ultima_evaluacion"]
        if resultado is None:
            st.markdown(
                """
                <div class="result-panel">
                  <div class="result-label">Resultado de la evaluación</div>
                  <div class="empty-note">Completa el formulario y selecciona <b>&nbsp;Evaluar paciente&nbsp;</b> para consultar la puntuación del modelo.</div>
                  <div class="small-print">Resultado individual del algoritmo.</div>
                </div>
                """, unsafe_allow_html=True,
            )
        else:
            prob = float(resultado["prob"])
            clase = int(resultado["clase"])
            etiqueta = "Clase 1 · Preeclampsia" if clase == 1 else "Clase 0 · Control"
            angulo = max(0., min(360., prob * 360.))
            st.markdown(
                f"""
                <div class="result-panel">
                  <div class="result-label">Resultado de la evaluación</div>
                  <span class="status-chip">RANDOM FOREST · SALIDA EXPERIMENTAL</span>
                  <div class="score-layout">
                    <div class="score-ring" style="--angle:{angulo:.2f}deg">
                      <div class="score-inner">
                        <div class="score-number">{prob:.1%}</div>
                        <div class="score-caption">Puntuación del modelo</div>
                      </div>
                    </div>
                    <div class="result-detail">
                      <div class="result-kicker">Clasificación algorítmica · umbral {umbral:.2f}</div>
                      <div class="class-line">{escape(etiqueta)}</div>
                      <div class="small-print">Una puntuación más alta representa una mayor tendencia del algoritmo a asignar la clase preeclampsia.</div>
                    </div>
                  </div>
                  <div class="footer-note">Puntuación predictiva del modelo; no equivale a riesgo clínico calibrado.</div>
                </div>
                """, unsafe_allow_html=True,
            )

            st.write("")
            with st.expander("¿Qué variables influyeron en el resultado? · SHAP", expanded=False):
                st.caption("Las contribuciones explican la puntuación del algoritmo, no causalidad biológica.")
                try:
                    entrada = pd.DataFrame(
                        [[resultado["valores"][v] for v in variables]], columns=variables
                    )
                    with st.spinner("Calculando explicación..."):
                        base, contrib = calcular_shap(entrada, prob)
                    tabla = pd.DataFrame({
                        "Variable": [NOMBRES.get(v, v) for v in paquete["seleccionadas_lasso"]],
                        "Contribución": contrib * 100,
                    }).sort_values("Contribución", key=lambda s: s.abs())
                    paleta = ["#11848d" if val >= 0 else "#9f6c93" for val in tabla["Contribución"]]
                    fig, ax = plt.subplots(figsize=(8, 4.25))
                    fig.patch.set_facecolor("white")
                    ax.set_facecolor("white")
                    ax.barh(tabla["Variable"], tabla["Contribución"], color=paleta, height=.63)
                    ax.axvline(0, color="#8ca2ac", linewidth=1)
                    ax.set_xlabel("Contribución a la puntuación (puntos porcentuales)")
                    ax.spines[["top", "right", "left"]].set_visible(False)
                    ax.tick_params(axis="y", length=0, labelsize=9)
                    ax.grid(axis="x", alpha=.13)
                    fig.tight_layout()
                    st.pyplot(fig, clear_figure=True)
                    plt.close(fig)
                    st.caption(f"Puntuación de referencia: {base:.1%} · Puntuación de este caso: {prob:.1%}.")
                    faltantes = [v for v in variables if pd.isna(resultado["valores"][v])]
                    if faltantes:
                        st.caption("Los valores 'No disponible' se imputaron según la mediana aprendida durante el entrenamiento.")
                except ImportError:
                    st.info("SHAP no está instalado. Instala las dependencias de requirements.txt.")
                except Exception as exc:
                    st.info("La puntuación sí está disponible, pero no fue posible calcular SHAP en este entorno.")
                    with st.expander("Ver detalle técnico"):
                        st.code(str(exc))
            boton_1, boton_2 = st.columns(2, gap="small")
            with boton_1:
                st.button("Nueva evaluación", on_click=nueva_evaluacion, use_container_width=True)
            with boton_2:
                st.download_button(
                    "Descargar informe (PDF)",
                    data=crear_informe_pdf(resultado),
                    file_name="PREMIA_ML_resultado_experimental.pdf",
                    mime="application/pdf",
                    use_container_width=True,
                )

st.markdown(
    '<div class="footer-note">PREMIA-ML · Versión de demostración con modelo retrospectivo. '
    'Uso académico. No validado para decisiones clínicas. Utilizar casos ficticios sin datos identificables.</div>',
    unsafe_allow_html=True,
)
