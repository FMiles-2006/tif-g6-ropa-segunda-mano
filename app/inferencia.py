"""Inferencia del TIF (Grupo 6): recorte de la prenda, preparación de la imagen y predicción con ONNX.

No depende de Streamlit ni de TensorFlow: la app y los tests usan solo estas funciones.
El preprocesamiento es EL MISMO que en el notebook (NB01 5.3 y NB02 celda 2): si cambia allá, cambia acá.
"""
from __future__ import annotations

import json
import os
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

LADO = 224                 # entrada de las dos redes (la CNN achica a 160 adentro del modelo)
UMBRAL_BLANCO = 245        # gris por encima del cual un píxel es fondo (el dataset trae el fondo borrado en blanco)
MARGEN_RECORTE = 0.05      # margen blanco alrededor de la prenda
REPO_HF = os.environ.get("TIF_G6_REPO_HF", "Franmiles/tif-g6-modelos")
CARPETA_LOCAL = Path(os.environ.get("TIF_G6_MODELOS", Path(__file__).resolve().parent.parent / "modelos"))

NOMBRES_RED = {"transfer_learning": "Transfer learning", "cnn_propia": "CNN propia (desde cero)"}
FRANJAS_PRECIO = {"bajo": "menos de 50", "medio": "entre 50 y 100", "alto": "más de 100"}


# ---------------------------------------------------------------- recorte y preparación
def fondo_es_blanco(im: Image.Image, umbral: int = UMBRAL_BLANCO, borde: int = 8, minimo: float = 0.85) -> bool:
    """True si el borde de la foto es casi todo blanco (como las fotos del dataset)."""
    g = np.asarray(im.convert("L"))
    marco = np.concatenate([g[:borde].ravel(), g[-borde:].ravel(), g[:, :borde].ravel(), g[:, -borde:].ravel()])
    return float((marco >= umbral).mean()) >= minimo


def recortar_prenda(im: Image.Image, umbral: int = UMBRAL_BLANCO, margen: float = MARGEN_RECORTE) -> Image.Image:
    """Rectángulo de todo lo que no es fondo blanco, completado con blanco hasta un cuadrado (NB01, 5.3)."""
    im = im.convert("RGB")
    filas, cols = np.nonzero(np.asarray(im.convert("L")) < umbral)
    if len(filas) == 0:
        return cuadrado_blanco(im)
    prenda = im.crop((cols.min(), filas.min(), cols.max() + 1, filas.max() + 1))
    lado = int(max(prenda.size) * (1 + 2 * margen))
    lienzo = Image.new("RGB", (lado, lado), "white")
    lienzo.paste(prenda, ((lado - prenda.width) // 2, (lado - prenda.height) // 2))
    return lienzo


def cuadrado_blanco(im: Image.Image) -> Image.Image:
    """Completa con blanco hasta un cuadrado sin recortar (para fotos sin fondo blanco)."""
    im = im.convert("RGB")
    lado = max(im.size)
    lienzo = Image.new("RGB", (lado, lado), "white")
    lienzo.paste(im, ((lado - im.width) // 2, (lado - im.height) // 2))
    return lienzo


def ajustar(im: Image.Image, zoom: float = 0.0, mover_x: float = 0.0, mover_y: float = 0.0) -> Image.Image:
    """Ajuste manual sobre el cuadrado: zoom de 0 (todo) a 1 (60 % del lado) y corrimiento de -1 a 1."""
    lado = im.width
    tam = int(round(lado * (1 - 0.6 * float(np.clip(zoom, 0, 1)))))
    libre = lado - tam
    x0 = int(round(libre / 2 * (1 + float(np.clip(mover_x, -1, 1)))))
    y0 = int(round(libre / 2 * (1 - float(np.clip(mover_y, -1, 1)))))     # mover_y > 0 = más arriba
    return im.crop((x0, y0, x0 + tam, y0 + tam))


def preparar(im: Image.Image, auto_recorte: bool = True, zoom: float = 0.0, mover_x: float = 0.0, mover_y: float = 0.0) -> np.ndarray:
    """Foto → arreglo float32 (1, 224, 224, 3) en [0, 255], como lo ven las redes (la escala va adentro de cada red)."""
    im = ImageOps.exif_transpose(im).convert("RGB")
    cuadrado = recortar_prenda(im) if (auto_recorte and fondo_es_blanco(im)) else cuadrado_blanco(im)
    cuadrado = ajustar(cuadrado, zoom, mover_x, mover_y)
    return np.asarray(cuadrado.resize((LADO, LADO), Image.BILINEAR), dtype=np.float32)[None]


# ---------------------------------------------------------------- modelos
@dataclass
class Red:
    clave: str
    nombre: str
    sesion: object
    entrada: str
    salidas: dict          # tarea -> nombre de la salida ONNX
    val: dict              # métricas de validación guardadas por el notebook


def _ruta(archivo: str) -> Path:
    local = CARPETA_LOCAL / archivo
    if local.exists():
        return local
    from huggingface_hub import hf_hub_download     # solo si no hay copia local
    return Path(hf_hub_download(REPO_HF, archivo))


@lru_cache(maxsize=1)
def manifiesto() -> dict:
    return json.loads(_ruta("modelos.json").read_text(encoding="utf-8"))


def _opciones():
    import onnxruntime as ort
    op = ort.SessionOptions()
    op.intra_op_num_threads = 2
    op.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    return op


@lru_cache(maxsize=1)
def cargar_redes() -> dict:
    import onnxruntime as ort
    m = manifiesto()
    redes = {}
    for clave, r in m["redes"].items():
        ses = ort.InferenceSession(str(_ruta(r["archivo"])), sess_options=_opciones(), providers=["CPUExecutionProvider"])
        redes[clave] = Red(clave, NOMBRES_RED.get(clave, clave), ses, r["entrada"], r["salidas"], r.get("val", {}))
    return redes


def predecir(red: Red, x: np.ndarray) -> dict:
    """Probabilidades por tarea: {tarea: {clase: prob}} con las clases del manifiesto."""
    clases = manifiesto()["clases"]
    nombres = [o.name for o in red.sesion.get_outputs()]
    salidas = dict(zip(nombres, red.sesion.run(None, {red.entrada: x.astype(np.float32)})))
    return {t: dict(zip(clases[t], salidas[nombre][0].astype(float))) for t, nombre in red.salidas.items()}


def frase(prob: dict) -> str:
    """Resumen en una línea de las tres salidas."""
    tipo = max(prob["tipo"], key=prob["tipo"].get)
    estado = max(prob["estado"], key=prob["estado"].get)
    precio = max(prob["precio"], key=prob["precio"].get)
    return f"Parece {tipo}, {estado}, con precio {precio} ({FRANJAS_PRECIO.get(precio, precio)})."
