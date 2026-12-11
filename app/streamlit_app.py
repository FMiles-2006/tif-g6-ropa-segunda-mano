"""App del TIF (Grupo 6): subís la foto de una prenda usada y dos redes dicen tipo, estado y franja de precio.

Correr:  streamlit run app/streamlit_app.py
Los modelos (ONNX + modelos.json) se bajan de Hugging Face o se leen de la carpeta modelos/ (ver README).
"""
import io
import sys
import threading
from pathlib import Path

import streamlit as st
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
import inferencia as inf  # noqa: E402

st.set_page_config(page_title="TIF G6 · Ropa de segunda mano", page_icon="👕", layout="wide")

COLORES = {"transfer_learning": "#2b6cb0", "cnn_propia": "#c05621"}
NOMBRE_TAREA = {"tipo": "Tipo de prenda", "estado": "Estado", "precio": "Franja de precio"}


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


def barras(prob: dict, color: str) -> str:
    # Barras en HTML (en el TP2 los componentes gráficos de Streamlit fallaban en la nube).
    filas = []
    for clase, p in sorted(prob.items(), key=lambda kv: -kv[1]):
        filas.append(
            f"<div style='display:flex;align-items:center;gap:8px;margin:2px 0;font-size:0.9rem'>"
            f"<div style='width:130px'>{clase}</div>"
            f"<div style='flex:1;background:#eee;border-radius:4px;height:14px'>"
            f"<div style='width:{100 * p:.1f}%;background:{color};height:14px;border-radius:4px'></div></div>"
            f"<div style='width:48px;text-align:right'>{100 * p:.0f}%</div></div>")
    return "".join(filas)


def otra_foto():
    st.session_state["uploader"] = st.session_state.get("uploader", 0) + 1
    for k in ("zoom", "mover_x", "mover_y"):
        st.session_state.pop(k, None)


@st.fragment
def seccion_predecir():
    subida = st.file_uploader("Subí una foto de la prenda (de frente, extendida, idealmente sobre fondo liso y claro)",
                              type=["jpg", "jpeg", "png", "webp"], key=f"subida_{st.session_state.get('uploader', 0)}")
    if subida is None:
        st.info("Tip: las redes aprendieron con fotos de prendas extendidas, de frente y con el fondo borrado en blanco. "
                "Cuanto más se parezca tu foto, mejor.")
        return
    datos = subida.getvalue()
    izq, der = st.columns([1, 1.6])
    with izq:
        auto = st.toggle("Recortar la prenda automáticamente (fondo blanco)", value=True)
        zoom = st.slider("Acercar", 0, 100, 0, format="%d%%", key="zoom") / 100
        mx = st.select_slider("Mover", options=[-1.0, -0.5, 0.0, 0.5, 1.0], value=0.0, key="mover_x",
                              format_func=lambda v: {-1.0: "más a la izquierda", -0.5: "a la izquierda", 0.0: "centro",
                                                     0.5: "a la derecha", 1.0: "más a la derecha"}[v])
        my = st.select_slider("Subir / bajar", options=[-1.0, -0.5, 0.0, 0.5, 1.0], value=0.0, key="mover_y",
                              format_func=lambda v: {-1.0: "más abajo", -0.5: "abajo", 0.0: "centro",
                                                     0.5: "arriba", 1.0: "más arriba"}[v])
        x, resultados = predecir_todo(datos, auto, zoom, mx, my)
        st.image(x[0].astype("uint8"), caption="Lo que ven las redes (224×224)", use_container_width=True)
        st.button("Probar otra foto", on_click=otra_foto, use_container_width=True)
    with der:
        for clave, prob in resultados.items():
            red = redes()[clave]
            st.markdown(f"#### {red.nombre}")
            st.markdown(f"**{inf.frase(prob)}**")
            cols = st.columns(3)
            for col, t in zip(cols, ("tipo", "estado", "precio")):
                with col:
                    st.markdown(f"<div style='font-weight:600;margin-bottom:4px'>{NOMBRE_TAREA[t]}</div>"
                                + barras(prob[t], COLORES.get(clave, "#555")), unsafe_allow_html=True)
            st.divider()
        st.caption("Precio: franja relativa del mercado sueco de segunda mano del dataset (bajo < 50, medio 50–100, alto > 100), "
                   "no un precio en pesos.")


def seccion_resultados():
    st.markdown("### Resultados en validación (F1 macro)")
    st.markdown("Las decisiones se tomaron con el conjunto de **validación** (dic-2023 a feb-2024). "
                "El F1 macro pesa igual a cada clase: con clases desbalanceadas es la métrica honesta.")
    try:
        filas = []
        for clave, red in redes().items():
            filas.append({"modelo": red.nombre, **{f"{t} · F1": red.val.get(t, {}).get("f1_macro") for t in ("tipo", "estado", "precio")},
                          **{f"{t} · accuracy": red.val.get(t, {}).get("accuracy") for t in ("tipo", "estado", "precio")}})
        st.dataframe(filas, hide_index=True, use_container_width=True)
    except Exception as e:  # sin modelos todavía
        st.warning(f"Todavía no hay modelos publicados ({e}).")
    st.markdown(
        "- **Baseline a superar** (Random Forest sobre la prenda en gris 64×64): tipo 0,595 · precio 0,438 de F1 macro.\n"
        "- **Tipo** es la tarea más sólida. **Estado** y **precio** tienen techo: el desgaste a veces no se ve de frente, "
        "el etiquetado es subjetivo y el precio depende de la marca, que no está en la foto.")


def seccion_como_funciona():
    st.markdown("""
### Cómo funciona
1. **Recorte:** si la foto tiene fondo blanco, se recorta la prenda y se centra en un cuadrado blanco (igual que en el entrenamiento).
2. **Dos redes, tres salidas cada una:** un tronco convolucional compartido y una rama por tarea.
   - **Transfer learning:** una red preentrenada en ImageNet, ajustada con fine-tuning gradual.
   - **CNN propia:** bloques residuales entrenados desde cero.
3. **Salidas:** tipo de prenda (10 clases), estado (buen estado / con desgaste) y franja de precio (bajo, medio, alto).

### Límites conocidos
- **Atajo de la percha:** muchas fotos del dataset tienen percha y etiqueta de precio, y la red las asocia con "buen estado".
- **Fondo:** las fotos del dataset tienen el fondo borrado (BiRefNet). Con fondos cargados la predicción empeora.
- **Precio:** es relativo al mercado sueco de segunda mano y cambió con el tiempo (en 2024 hay menos prendas de precio alto).

**Datos:** Clothing Dataset for Second-Hand Fashion (RISE, Wargön Innovation, Myrorna; CC BY 4.0).
**Trabajo Integrador Final · IAyAA II · UCA Rosario 2026 · Grupo 6.**
""")


_precarga()
st.title("👕 ¿Qué prenda es, en qué estado está y cuánto vale?")
st.caption("TIF · IAyAA II · UCA Rosario · Grupo 6 — CNN propia y transfer learning sobre ropa de segunda mano")
t1, t2, t3 = st.tabs(["Predecir", "Resultados del proyecto", "Cómo funciona"])
with t1:
    try:
        redes()
        seccion_predecir()
    except Exception as e:
        st.error(f"No se pudieron cargar los modelos: {e}. Revisá el README (carpeta modelos/ o repo de Hugging Face).")
with t2:
    seccion_resultados()
with t3:
    seccion_como_funciona()
