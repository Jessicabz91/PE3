"""PREeML: aplicación de investigación con pipeline LASSO + Random Forest guardado."""
from pathlib import Path
import pandas as pd
import streamlit as st
import joblib
# Importar definición antes de deserializar el pipeline.
from selector_lasso_pe import SelectorLassoPE  # noqa: F401

ROOT = Path(__file__).resolve().parent
st.set_page_config(page_title="PREeML · Predicción de preeclampsia", page_icon="🩺", layout="centered")
st.markdown("""<style>
.block-container {max-width: 820px; padding-top: 1.7rem;}
div[data-testid="stMetric"] {border:1px solid rgba(128,128,128,.2); padding:12px; border-radius:12px;}
.stButton button, div[data-testid="stFormSubmitButton"] button {border-radius:12px; font-weight:700;}
</style>""", unsafe_allow_html=True)

@st.cache_resource(show_spinner="Cargando el modelo...")
def cargar_modelo():
    objeto = joblib.load(ROOT / 'modelo_PE_LASSO_RF.joblib')
    if not isinstance(objeto, dict) or 'pipeline' not in objeto or 'columnas' not in objeto:
        raise ValueError('Formato de modelo inesperado: faltan pipeline o columnas')
    return objeto

try:
    datos = cargar_modelo()
except Exception as exc:
    st.error(f"No se pudo cargar el modelo: {exc}")
    st.stop()

modelo = datos['pipeline']
columnas = list(datos['columnas'])
umbral = float(datos.get('umbral', 0.5))
if len(columnas) != 7:
    st.error(f'El formulario espera 7 variables, pero el archivo contiene {len(columnas)}.')
    st.stop()

st.title('🩺 PREeML')
st.caption('Modelo exploratorio de investigación · Propuesta 2B · LASSO + Random Forest')
st.warning('**Uso exclusivamente académico.** Modelo no validado clínicamente; no sirve para diagnóstico, tratamiento ni decisiones sobre pacientes reales.')

tab1, tab2, tab3 = st.tabs(['Evaluar caso', 'Desempeño', 'Acerca del modelo'])
with tab1:
    st.subheader('Características maternas')
    st.caption('Introduce un caso ficticio para demostrar el funcionamiento del algoritmo. No ingreses información identificable.')
    opciones = {'No': 0, 'Sí': 1}
    with st.form('formulario_caso'):
        edad = st.number_input('Edad materna (años)', min_value=12, max_value=60, value=28, step=1)
        nulip = st.selectbox('Nuliparidad (sin partos previos)', ['No', 'Sí'], index=1,
            help='Nuliparidad no significa necesariamente primer embarazo: puede haber embarazos previos sin parto.')
        antpe = st.selectbox('Antecedente personal de preeclampsia', ['No', 'Sí'], index=0)
        hac = st.selectbox('Hipertensión arterial crónica', ['No', 'Sí'], index=0)
        dm = st.selectbox('Diabetes mellitus', ['No', 'Sí'], index=0)
        fhta = st.selectbox('Antecedentes familiares de hipertensión arterial', ['No', 'Sí'], index=0)
        fdm = st.selectbox('Antecedentes familiares de diabetes mellitus', ['No', 'Sí'], index=0)
        predecir = st.form_submit_button('🔎 Ejecutar Random Forest', type='primary', use_container_width=True)
    if predecir:
        entrada = pd.DataFrame([{
            'Edad materna': edad,
            'Nuliparidad': opciones[nulip],
            'Antecedente de preeclampsia': opciones[antpe],
            'Hipertensión arterial crónica': opciones[hac],
            'Diabetes mellitus': opciones[dm],
            'Fam_HTA_01': opciones[fhta],
            'Fam_DM_01': opciones[fdm],
        }], columns=columnas)
        try:
            probabilidades = modelo.predict_proba(entrada)[0]
            clases = list(modelo.classes_)
            indice_pe = clases.index(1)
            puntuacion = float(probabilidades[indice_pe])
            clasificacion = int(puntuacion >= umbral)
            st.divider()
            st.subheader('Resultado del algoritmo')
            a, b = st.columns(2)
            a.metric('Puntuación del modelo', f'{puntuacion:.1%}')
            b.metric('Umbral de clasificación', f'{umbral:.0%}')
            if clasificacion:
                st.info('**Clasificación del algoritmo: 1 (preeclampsia).** La puntuación supera o iguala el umbral de investigación.')
            else:
                st.success('**Clasificación del algoritmo: 0 (control).** La puntuación queda por debajo del umbral de investigación.')
            st.progress(min(1.0, max(0.0, puntuacion)))
            st.caption('La puntuación es la salida predict_proba del modelo; no es una probabilidad clínica calibrada. Una clasificación negativa no descarta preeclampsia.')
            with st.expander('Ver variables exactas introducidas'):
                st.dataframe(entrada.T.rename(columns={0: 'Valor'}), use_container_width=True)
        except Exception as exc:
            st.error(f'Error durante la predicción: {exc}')

with tab2:
    st.subheader('Resultados registrados en el conjunto de prueba')
    c1, c2, c3 = st.columns(3)
    c1.metric('AUC ROC', f"{datos['AUC_prueba']:.3f}")
    c2.metric('Sensibilidad', f"{datos['sensibilidad']:.1%}")
    c3.metric('Especificidad', f"{datos['especificidad']:.1%}")
    st.caption('Métricas guardadas en el modelo; no recalculadas aquí. No constituyen validación externa ni clínica.')

with tab3:
    st.subheader('Arquitectura del modelo')
    st.write('**Pipeline:** imputación de faltantes → estandarización → selección LASSO → Random Forest.')
    st.write('**Configuración:**', datos.get('configuracion', 'No disponible'))
    st.write('**Variables de entrada:**')
    st.dataframe(pd.DataFrame({'Variable': columnas}), hide_index=True, use_container_width=True)
    st.write('**Variables seleccionadas por LASSO (guardadas en el modelo):**')
    st.write(', '.join(datos.get('seleccionadas_lasso', [])))
    try:
        rf = modelo.named_steps['rf']
        elegidas = datos.get('seleccionadas_lasso', [])
        if len(elegidas) == len(rf.feature_importances_):
            importancias = pd.Series(rf.feature_importances_, index=elegidas).sort_values()
            st.write('**Importancia global de variables (Random Forest)**')
            st.bar_chart(importancias)
    except (AttributeError, KeyError, ValueError):
        pass
    st.caption('La importancia de variables no implica causalidad ni explica por sí misma una predicción individual.')
    st.caption('Versión de investigación · Variables binarias codificadas 0 = no; 1 = sí. Sin cesáreas previas, IMC ni presión arterial medida.')
