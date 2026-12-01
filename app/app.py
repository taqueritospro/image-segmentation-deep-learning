''' Interfaz web para segmentar fotos con los modelos entrenados '''

import sys
from pathlib import Path

import numpy as np
import streamlit as st
import tensorflow as tf

# Los scripts del proyecto están en src/, se agrega esa carpeta a las rutas donde Python busca módulos para poder importarlos
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from config import MODELS_DIR
from explore_data import load_class_names
from predict import COLORS, colorize, detected_classes, find_real_mask, image_metrics, load_image, predict_mask

# Número de clases que se muestran en la leyenda
LEGEND_CLASSES = 15


@st.cache_resource
def get_model(experiment):
    ''' Carga el modelo una sola vez y lo reutiliza en cada predicción '''

    # Streamlit vuelve a correr todo el script cada vez que cambia algo en la página, con cache_resource el modelo no se vuelve a cargar
    return tf.keras.models.load_model(MODELS_DIR / f"{experiment}.keras", compile=False)


def show_legend(predicted, names):
    ''' Muestra un cuadro del color de cada clase detectada con su nombre y el porcentaje de la foto que ocupa '''

    classes, counts = detected_classes(predicted, LEGEND_CLASSES)
    for class_id, count in zip(classes, counts):

        # Un cuadro de 20x20 píxeles relleno con el color de la clase
        square = np.zeros((20, 20, 3), dtype=np.uint8)
        square[:, :] = COLORS[class_id]

        color_column, text_column = st.columns([1, 12])
        color_column.image(square, width=20)
        text_column.write(f"{names[class_id + 1]}: {count / predicted.size * 100:.1f}%")


def main():
    ''' Arma la página: elegir el modelo, subir una foto y mostrar su segmentación '''

    st.set_page_config(page_title="Segmentación de escenas", layout="wide")
    st.title("Segmentación semántica de escenas con U-Net")

    # Los modelos disponibles son los archivos .keras que hay en models/
    experiments = []
    for path in sorted(MODELS_DIR.glob("*_final.keras")):
        experiments.append(path.stem)

    if len(experiments) == 0:
        st.error("No hay modelos exportados en models/, primero hay que exportar uno con src/export_model.py")
        return

    # Por defecto se elige el último modelo de la lista
    experiment = st.sidebar.selectbox("Modelo", experiments, index=len(experiments) - 1)
    st.sidebar.caption("U-Net entrenada desde cero con ADE20K, 150 clases")

    uploaded = st.file_uploader("Sube una foto", type=["jpg", "jpeg", "png"])
    if uploaded is None:
        st.info("Sube una foto para ver la máscara que predice el modelo")
        return

    original, image = load_image(uploaded)
    with st.spinner("Segmentando la foto..."):
        predicted = predict_mask(get_model(experiment), image, original.shape)

    # Si la foto es del dataset se busca su máscara real por el nombre del archivo
    real = find_real_mask(uploaded.name)

    # La máscara encima de la foto es mitad foto y mitad color
    overlay = (0.5 * original + 0.5 * colorize(predicted)).astype(np.uint8)

    if real is None:
        columns = st.columns(3)
    else:
        columns = st.columns(4)

    # width="stretch" hace que cada imagen ocupe todo el ancho de su columna
    columns[0].image(original, caption="Foto original", width="stretch")
    columns[1].image(colorize(predicted), caption="Máscara predicha", width="stretch")
    columns[2].image(overlay, caption="Predicción sobre la foto", width="stretch")

    if real is not None:
        columns[3].image(colorize(real), caption="Máscara real", width="stretch")
        accuracy, miou = image_metrics(real, predicted)
        st.write(f"Exactitud por píxel: {accuracy:.3f}, mIoU de la imagen: {miou:.3f}")
    else:
        st.caption("Esta foto no pertenece al dataset, por eso no hay máscara real ni métricas")

    st.subheader("Clases detectadas")
    show_legend(predicted, load_class_names())


if __name__ == "__main__":
    main()
