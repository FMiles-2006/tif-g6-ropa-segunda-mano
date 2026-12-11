# TIF · Ropa de segunda mano — Grupo 6

**Trabajo Integrador Final · Inteligencia Artificial y Aprendizaje Automático II · UCA Rosario · 2026**
Martín Masuelli · Francisco Miles · Tomás Lizazu · Bautista Verna · Juan Diego Ancarani · Manuel Lafosse

A partir de la foto de frente de una prenda usada, dos redes neuronales predicen:

| Salida | Clases |
|---|---|
| **Tipo de prenda** | 10 (remera, pantalón, vestido, buzo / sweater, …) |
| **Estado** | buen estado · con desgaste |
| **Franja de precio** | bajo · medio · alto (relativa al mercado sueco de segunda mano del dataset) |

- **CNN propia** desde cero (bloques residuales), con un tronco compartido y una rama por tarea.
- **Transfer learning** (ResNet50 / EfficientNetB0 preentrenadas en ImageNet), con fine-tuning gradual.

## Estructura

```
notebooks/   TIF_G6_01_Auditoria.ipynb   auditoría, partición por fecha sin fugas, baselines
             TIF_G6_02_Modelos.ipynb     transfer learning, CNN, análisis de errores, test y export a ONNX
app/         streamlit_app.py            la app (subís una foto → tipo, estado y precio)
             inferencia.py               recorte + preparación + predicción con ONNX (sin TensorFlow)
tests/       test_inferencia.py          tests de aceptación (pytest)
modelos/     (no se versiona)            transfer_learning.onnx, cnn_propia.onnx, modelos.json
```

## Correr la app

```bash
pip install -r app/requirements.txt
streamlit run app/streamlit_app.py
```

Los modelos se buscan primero en `modelos/` (el zip que descarga la sección 10 del NB02, descomprimido ahí) y, si no están,
se bajan del repo de Hugging Face `Franmiles/tif-g6-modelos` (se puede cambiar con la variable `TIF_G6_REPO_HF`).
En Streamlit Community Cloud: *New app* → este repo → `app/streamlit_app.py`.

## Tests

```bash
pip install -r requirements-dev.txt
pytest -q
```

Verifican el recorte de la prenda, la preparación de la imagen (forma, tipo y escala que esperan las redes), el ajuste manual
y la lectura de las salidas del modelo. Si hay modelos en `modelos/`, también prueban que den probabilidades válidas.

## Datos y reglas

- Dataset: [Clothing Dataset for Second-Hand Fashion](https://doi.org/10.5281/zenodo.13788681) (RISE, Wargön Innovation y Myrorna; CC BY 4.0),
  versión de Hugging Face `fnauman/fashion-second-hand-front-only-rgb` (fondo borrado por los autores con BiRefNet).
- Partición **por fecha** (train sep-2022 a nov-2023 · validación dic-2023 a feb-2024 · test mar-may 2024), sin duplicados entre conjuntos.
- Todas las decisiones se toman en validación; el test se evalúa una sola vez.
- **No se versionan imágenes, modelos ni zips** (ver `.gitignore`). Los notebooks se guardan sin salidas.
