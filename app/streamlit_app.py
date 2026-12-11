"""App del TIF (Grupo 6): subís la foto de una prenda usada y dos redes dicen tipo, estado y franja de precio.

Correr:  streamlit run app/streamlit_app.py
Los modelos (ONNX + modelos.json) se bajan de Hugging Face o se leen de la carpeta modelos/ (ver README).
El diseño (Montserrat, tarjetas blancas, acento coral) está en estilos.css; los resultados se dibujan en HTML
porque los componentes gráficos de Streamlit no permiten ese nivel de detalle (y en el TP2 fallaban en la nube).
"""
import html
import io
import sys
import threading
from pathlib import Path

import streamlit as st
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
import inferencia as inf  # noqa: E402

st.set_page_config(page_title="TIF G6 · Ropa de segunda mano", layout="wide")

CORAL, OSCURO = "#f06a6a", "#2b2b2b"
ESTILO_RED = {"transfer_learning": (CORAL, "preentrenada en ImageNet"), "cnn_propia": (OSCURO, "desde cero")}
NOMBRE_TAREA = {"tipo": "Tipo de prenda", "estado": "Estado", "precio": "Precio"}
CLASES_VISIBLES = {"tipo": 4}          # en tipo se muestran solo las 4 más probables (son 10 clases)
POS_X = {-1.0: "más a la izquierda", -0.5: "a la izquierda", 0.0: "centro", 0.5: "a la derecha", 1.0: "más a la derecha"}
POS_Y = {-1.0: "más abajo", -0.5: "abajo", 0.0: "centro", 0.5: "arriba", 1.0: "más arriba"}


# ---------------------------------------------------------------- estilos
def aplicar_estilos():
    css = (Path(__file__).resolve().parent / "estilos.css").read_text(encoding="utf-8")
    st.markdown(f"<style>{css}</style>", unsafe_allow_html=True)


def encabezado():
    st.markdown(
        "<div class='kick'>Ropa de segunda mano</div><h1 class='titulo'>Analizá tu prenda</h1>"
        "<div class='sub'>Subí la foto de frente de una prenda usada y dos redes neuronales estiman qué es, "
        "en qué estado está y en qué franja de precio cae.</div>", unsafe_allow_html=True)


# ---------------------------------------------------------------- modelos
@st.cache_resource(show_spinner=False)
def _precarga():
    # Baja y abre los modelos en segundo plano apenas arranca la app, para que la primera predicción sea rápida.
    hilo = threading.Thread(target=_cargar_silencioso, daemon=True)
    hilo.start()
    return hilo


def _cargar_silencioso():
    try:
        inf.cargar_redes()
    except Exception:
        pass


@st.cache_resource(show_spinner="Cargando los modelos…")
def redes():
    return inf.cargar_redes()


@st.cache_data(show_spinner=False, max_entries=8)
def foto(datos: bytes) -> Image.Image:
    return Image.open(io.BytesIO(datos)).convert("RGB")


@st.cache_data(show_spinner=False, max_entries=32)
def predecir_todo(datos: bytes, auto: bool, zoom: float, mx: float, my: float):
    x = inf.preparar(foto(datos), auto, zoom, mx, my)
    return x, {clave: inf.predecir(red, x) for clave, red in redes().items()}


# ---------------------------------------------------------------- tarjetas de resultado (HTML)
def _pct(p: float) -> str:
    return f"{100 * p:.0f}%"


def tarjeta_tarea(tarea: str, prob: dict, color: str) -> str:
    orden = sorted(prob.items(), key=lambda kv: -kv[1])
    ganadora, p_gan = orden[0]
    visibles = orden[:CLASES_VISIBLES.get(tarea, len(orden))]
    barras = "".join(
        f"<div class='bar'><span class='n'>{html.escape(c)}</span><span class='v'>{_pct(p)}</span>"
        f"<div class='tr'><i style='width:{100 * p:.1f}%;background:{color};opacity:{1 if c == ganadora else 0.35}'></i></div></div>"
        for c, p in visibles)
    return (f"<div class='t'><div class='k'>{NOMBRE_TAREA[tarea]}</div>"
            f"<div class='w'><b>{html.escape(ganadora)}</b><span>{_pct(p_gan)}</span></div>{barras}</div>")


def tarjeta_red(clave: str, nombre: str, prob: dict) -> str:
    color, detalle = ESTILO_RED.get(clave, (OSCURO, ""))
    tareas = "".join(tarjeta_tarea(t, prob[t], color) for t in ("tipo", "estado", "precio"))
    return (f"<div class='card red'><div class='rh'><span class='tag' style='color:{color}'>{html.escape(nombre)}</span>"
            f"<small>{detalle}</small></div><div class='fr'>{html.escape(inf.frase(prob))}</div>"
            f"<div class='tres'>{tareas}</div></div>")


# ---------------------------------------------------------------- pestaña Analizar
def otra_foto():
    st.session_state["uploader"] = st.session_state.get("uploader", 0) + 1
    for k in ("zoom", "mover_x", "mover_y"):
        st.session_state.pop(k, None)


@st.fragment
def seccion_analizar():
    subida = st.file_uploader(
        "Subí una foto de la prenda: de frente y extendida, idealmente sobre fondo liso y claro",
        type=["jpg", "jpeg", "png", "webp"], key=f"subida_{st.session_state.get('uploader', 0)}")
    if subida is None:
        st.markdown("<div class='tip'>Las redes aprendieron con fotos de prendas extendidas, de frente y con el fondo "
                    "borrado en blanco. Cuanto más se parezca tu foto, mejor.</div>", unsafe_allow_html=True)
        return
    datos = subida.getvalue()
    izq, der = st.columns([1, 1.55], gap="large")
    with izq:
        with st.container(border=True):
            auto = st.toggle("Recortar la prenda automáticamente", value=True)
            zoom = st.slider("Acercar", 0, 100, 0, format="%d%%", key="zoom") / 100
            mx = st.select_slider("Mover", options=list(POS_X), value=0.0, key="mover_x", format_func=POS_X.get)
            my = st.select_slider("Subir / bajar", options=list(POS_Y), value=0.0, key="mover_y", format_func=POS_Y.get)
            x, resultados = predecir_todo(datos, auto, zoom, mx, my)
            st.image(x[0].astype("uint8"), caption="Lo que ven las redes · 224 × 224", use_container_width=True)
            st.button("Probar otra foto", on_click=otra_foto, use_container_width=True)
    with der:
        tarjetas = "".join(tarjeta_red(clave, redes()[clave].nombre, prob) for clave, prob in resultados.items())
        st.markdown(tarjetas + "<p class='nota'>Tipo muestra las 4 clases más probables. Precio: franja relativa del "
                    "mercado sueco de segunda mano del dataset (bajo &lt; 50, medio 50–100, alto &gt; 100), "
                    "no un precio en pesos.</p>", unsafe_allow_html=True)


# ---------------------------------------------------------------- pestañas de texto
def seccion_resultados():
    try:
        filas = list(redes().values())
    except Exception as e:  # sin modelos todavía
        st.markdown(f"<div class='card doc'><h3>Resultados en validación</h3><p>Todavía no hay modelos publicados "
                    f"({html.escape(str(e))}).</p></div>", unsafe_allow_html=True)
        return
    bloques = ""
    for red in filas:
        color, detalle = ESTILO_RED.get(red.clave, (OSCURO, ""))
        kpis = "".join(
            f"<div class='kpi'><div class='k'>{NOMBRE_TAREA[t]}</div>"
            f"<div class='v'>{red.val.get(t, {}).get('f1_macro', float('nan')):.3f}</div>"
            f"<div class='s'>accuracy {red.val.get(t, {}).get('accuracy', float('nan')):.3f}</div></div>"
            for t in ("tipo", "estado", "precio"))
        bloques += (f"<div class='rh' style='margin-top:18px'><span class='tag' style='color:{color}'>{html.escape(red.nombre)}</span>"
                    f"<small>{detalle}</small></div><div class='kpis'>{kpis}</div>")
    st.markdown(
        "<div class='card doc'><h3>Resultados en validación</h3>"
        "<p>F1 macro sobre el conjunto de validación (dic-2023 a feb-2024): pesa igual a cada clase, que es lo honesto "
        "con clases desbalanceadas. Debajo de cada número, la accuracy.</p>"
        f"{bloques}<p class='nota'>Baseline a superar (Random Forest sobre la prenda en gris 64 × 64): tipo 0,595 · "
        "precio 0,438. En estado, con dos clases, el azar da 0,5.</p><div class='sep'></div>"
        "<p><b>Tipo</b> es la tarea más sólida. <b>Estado</b> y <b>precio</b> tienen techo: el desgaste a veces no se ve "
        "de frente, el etiquetado es subjetivo y el precio depende de la marca, que no está en la foto.</p></div>",
        unsafe_allow_html=True)


def seccion_como_funciona():
    st.markdown("""
<div class='card doc'><h3>Cómo funciona</h3><ol>
<li><b>Recorte.</b> Si la foto tiene fondo blanco, se recorta la prenda y se centra en un cuadrado blanco, igual que en el entrenamiento.</li>
<li><b>Dos redes, tres salidas cada una.</b> Un tronco convolucional compartido y una rama por tarea.<ul>
<li><b>Transfer learning:</b> red preentrenada en ImageNet, ajustada con fine-tuning gradual.</li>
<li><b>CNN propia:</b> bloques residuales entrenados desde cero.</li></ul></li>
<li><b>Salidas.</b> Tipo de prenda (10 clases), estado (buen estado o con desgaste) y franja de precio (bajo, medio, alto).</li></ol>
<div class='sep'></div><h3>Límites conocidos</h3><ul>
<li><b>Atajo de la percha.</b> Muchas fotos tienen percha y etiqueta de precio, y la red las asocia con buen estado.</li>
<li><b>Fondo.</b> Las fotos del dataset tienen el fondo borrado (BiRefNet); con fondos cargados la predicción empeora.</li>
<li><b>Precio.</b> Es relativo al mercado sueco de segunda mano y cambió con el tiempo.</li></ul>
<div class='sep'></div><p class='nota'>Datos: Clothing Dataset for Second-Hand Fashion (RISE, Wargön Innovation, Myrorna; CC BY 4.0).
Trabajo Integrador Final · IAyAA II · UCA Rosario 2026 · Grupo 6.</p></div>
""", unsafe_allow_html=True)


# ---------------------------------------------------------------- página
_precarga()
aplicar_estilos()
encabezado()
t1, t2, t3 = st.tabs(["Analizar", "Resultados", "Cómo funciona"])
with t1:
    try:
        redes()
        seccion_analizar()
    except Exception as e:
        st.error(f"No se pudieron cargar los modelos: {e}. Revisá el README (carpeta modelos/ o repo de Hugging Face).")
with t2:
    seccion_resultados()
with t3:
    seccion_como_funciona()
