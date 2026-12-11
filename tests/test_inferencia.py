"""Tests de aceptación de la inferencia (Hito 3). No necesitan GPU, TensorFlow ni los modelos reales.

Correr:  pytest -q
"""
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "app"))
import inferencia as inf  # noqa: E402

CLASES = {"tipo": ["buzo / sweater", "pantalón", "remera"], "estado": ["con desgaste", "buen estado"],
          "precio": ["bajo", "medio", "alto"]}


def foto_dataset(ancho=360, alto=640, caja=(100, 200, 260, 520), color=(200, 30, 30)):
    """Como las del dataset: fondo blanco y una prenda (rectángulo de color)."""
    im = Image.new("RGB", (ancho, alto), "white")
    im.paste(Image.new("RGB", (caja[2] - caja[0], caja[3] - caja[1]), color), caja[:2])
    return im


def test_detecta_fondo_blanco():
    assert inf.fondo_es_blanco(foto_dataset())
    assert not inf.fondo_es_blanco(Image.new("RGB", (300, 300), (90, 120, 60)))


def test_recorte_es_cuadrado_y_contiene_la_prenda_centrada():
    rec = inf.recortar_prenda(foto_dataset())
    assert rec.width == rec.height
    a = np.asarray(rec)
    rojos = np.argwhere((a[..., 0] > 150) & (a[..., 1] < 80))
    assert len(rojos) > 0
    centro = rojos.mean(0)
    assert np.allclose(centro, np.array(a.shape[:2]) / 2, atol=3)      # la prenda queda en el centro
    assert (a[0] > 240).all()                                          # con margen blanco arriba


def test_recorte_de_foto_toda_blanca_no_falla():
    rec = inf.recortar_prenda(Image.new("RGB", (100, 200), "white"))
    assert rec.size == (200, 200)


def test_preparar_devuelve_lo_que_esperan_las_redes():
    x = inf.preparar(foto_dataset())
    assert x.shape == (1, inf.LADO, inf.LADO, 3) and x.dtype == np.float32
    assert x.min() >= 0 and x.max() <= 255 and x.max() > 1              # escala 0-255: la normalización va dentro de cada red


def test_foto_sin_fondo_blanco_no_se_recorta_pero_queda_cuadrada():
    im = Image.new("RGB", (400, 200), (90, 120, 60))
    x = inf.preparar(im)
    assert x.shape == (1, inf.LADO, inf.LADO, 3)
    assert (x[0, 0, :, :] == 255).all()                                 # franja blanca de relleno arriba


def test_zoom_y_corrimiento():
    cuadrado = Image.new("RGB", (100, 100), "white")
    assert inf.ajustar(cuadrado, 0).size == (100, 100)
    assert inf.ajustar(cuadrado, 1).size == (40, 40)
    # "más arriba" (mover_y = 1) toma la parte de arriba de la foto
    im = Image.new("RGB", (100, 100), "white")
    im.paste(Image.new("RGB", (100, 50), "black"), (0, 0))
    arriba = np.asarray(inf.ajustar(im, 1, 0, 1))
    assert arriba.mean() < 50


class SesionFalsa:
    """Imita una sesión de onnxruntime con tres salidas con nombres arbitrarios."""
    def get_outputs(self):
        return [SimpleNamespace(name=n) for n in ("out_a", "out_b", "out_c")]

    def run(self, _, feeds):
        n = next(iter(feeds.values())).shape[0]
        return [np.tile([[0.1, 0.7, 0.2]], (n, 1)), np.tile([[0.2, 0.8]], (n, 1)), np.tile([[0.6, 0.3, 0.1]], (n, 1))]


def test_predecir_y_frase(monkeypatch):
    monkeypatch.setattr(inf, "manifiesto", lambda: {"clases": CLASES})
    red = inf.Red("cnn_propia", "CNN", SesionFalsa(), "imagen", {"tipo": "out_a", "estado": "out_b", "precio": "out_c"}, {})
    prob = inf.predecir(red, np.zeros((1, 224, 224, 3), np.float32))
    assert set(prob) == {"tipo", "estado", "precio"}
    for t, p in prob.items():
        assert list(p) == CLASES[t] and abs(sum(p.values()) - 1) < 1e-6
    assert inf.frase(prob) == "Parece pantalón, buen estado, con precio bajo (menos de 50)."


@pytest.mark.skipif(not (inf.CARPETA_LOCAL / "modelos.json").exists(), reason="sin modelos locales (carpeta modelos/)")
def test_modelos_reales_dan_probabilidades():
    x = inf.preparar(foto_dataset())
    for red in inf.cargar_redes().values():
        prob = inf.predecir(red, x)
        for t, p in prob.items():
            assert abs(sum(p.values()) - 1) < 1e-3, (red.clave, t)
