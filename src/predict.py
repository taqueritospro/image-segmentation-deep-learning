''' Segmenta fotos con un modelo entrenado y guarda una figura por foto con la máscara predicha y las clases detectadas '''

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf
from matplotlib.patches import Patch
from PIL import Image, ImageOps

from config import ANNOTATIONS_DIR, IMG_SIZE, MODELS_DIR, NUM_CLASSES, RESULTS_DIR, SEED, SPLITS
from explore_data import load_class_names

# Número máximo de clases que se muestran, de la que ocupa más área a la que ocupa menos
LEGEND_CLASSES = 10

# Un color fijo por clase
COLORS = np.random.default_rng(SEED).integers(0, 256, (NUM_CLASSES, 3), dtype = np.uint8)

def load_image(path):
    ''' Lee una foto con 3 canales y regresa la foto original y la versión preparada del modelo '''

    # exif_transpose endereza las fotos de celular que muchas veces se guardan giradas con una etiqueta de orientación
    with Image.open(path) as photo:
        original = np.array(ImageOps.exif_transpose(photo).convert("RGB"))

    # El mismo preprocesamiento del entrenamiento que es redimensionar, redondear a enteros y valores entre 0 y 1
    resized = tf.image.resize(original, (IMG_SIZE, IMG_SIZE), method = "bilinear")
    resized = tf.cast(tf.clip_by_value(tf.round(resized), 0, 255), tf.float32) / 255.0
    
    return original, resized

def predict_mask(model, image, original_shape):
    ''' Predice la clase de cada pixel y regresa la máscara al tamaño original de la foto '''

    # El modelo recibe batches, así que se agrega una dimensión para tener un batch de una sola foto
    logits = model(image[tf.newaxis, ...], training = False)

    # La clase de cada píxel es la de mayor calificación, el último eje es el de las 150 clases
    mask = tf.argmax(logits[0], axis = -1)

    # Vecino más cercano para regresar al tamaño original sin mezclar clases
    mask = tf.image.resize(mask[..., tf.newaxis], original_shape[:2], method = "nearest")

    return mask[..., 0].numpy().astype(np.int32)

def find_real_mask(path):
    ''' Busca la máscara real si la foto pertenece al dataset, regresa None si no existe '''

    for split in SPLITS:
        mask_path = ANNOTATIONS_DIR / split / (Path(path).stem + ".png")
        
        if mask_path.exists():
            mask = np.array(Image.open(mask_path)).astype(np.int32)
            
            # Igual que en el entrenamiento las clases 1 a 150 pasan de 0 a 149 y la clase 0 queda en -1 para ignorarse
            return mask - 1

    return None

def image_metrics(real, predicted):
    ''' Exactitud por píxel y mIoU de una sola imagen, sin contar los píxeles de la clase 0 '''

    # Solo se comparan los píxeles que no son de la clase 0
    valid = real >= 0
    real = real[valid]
    predicted = predicted[valid]

    accuracy = np.mean(real == predicted)

    # El IoU se calcula para cada clase que aparece en la máscara real o en la predicha
    ious = []
    for class_id in np.unique(np.concatenate([real, predicted])):
        intersection = np.sum((real == class_id) & (predicted == class_id))
        union = np.sum((real == class_id) | (predicted == class_id))
        ious.append(intersection / union)

    return accuracy, np.mean(ious)

def colorize(mask):
    ''' Convierte una máscara de clases en una imagen de colores, los píxeles ignorados quedan en negro '''

    # Cada número de clase se usa como índice en la tabla de colores
    colored = COLORS[np.clip(mask, 0, NUM_CLASSES -1)]
    colored[mask < 0] = 0

    return colored

def detected_classes(predicted, count):
    ''' Regresa las clases de la predicción con su número de píxel de la que ocupa más área a la que ocupa menos '''

    classes, counts = np.unique(predicted, return_counts = True)

    # argsort ordena de menor a mayor, [::-1] lo invierte y [:count] se queda con las primeras
    order = np.argsort(counts)[::-1][:count]

    return classes[order], counts[order]

def save_figure(original, predicted, real, names, output_file):
    ''' GUarda la foto original, la máscara predicha, la máscara sobre la foto y la máscara real si existe '''

    # La máscara encima de la foto es mitad foto y mitad color
    overlay = (0.5 * original + 0.5 * colorize(predicted)).astype(np.uint8)

    panels = [("Foto original", original), ("Máscara predicha", colorize(predicted)), ("Predicción sobre la foto", overlay)]

    if real is not None:
        panels.append(("Máscara real", colorize(real)))

    fig, axes = plt.subplots(1, len(panels), figsize = (4 * len(panels), 4.5))

    for i in range(len(panels)):
        title, picture = panels[i]
        axes[i].imshow(picture)
        axes[i].set_title(title)
        axes[i].axis("off")

    # Leyenda con un cuadro del color de cada clase detectada
    classes, counts = detected_classes(predicted, LEGEND_CLASSES)
    handles = []
    for class_id in classes:
        handles.append(Patch(color = COLORS[class_id] / 255, label = names[class_id + 1]))

    fig.legend(handles = handles, loc = "lower center", ncol = 5, frameon = False)

    # rect deja libre la parte de abajo de la figura para la leyenda
    fig.tight_layout(rect = (0, 0.12, 1, 1))
    fig.savefig(output_file, dpi = 150, bbox_inches = "tight")
    plt.close(fig)

def main():
    ''' Pide un modelo y una o varias fotos y las segmenta cada una e imprime las clases detectadas '''

    experiment = input("Ingrese el nombre del modelo a usar: ").strip()

    # Se vuelve a pedir el nombre hasta que exista el modelo en models/
    while not (MODELS_DIR / f"{experiment}.keras").exists():
        print(f"No existe models/{experiment}.keras, intenta de nuevo")
        experiment = input("Ingrese el nombre del modelo a usar: ").strip()

    output_dir = RESULTS_DIR / "predicciones" / experiment
    output_dir.mkdir(parents = True, exist_ok = True)

    # compile = False porque solo se necesita el modelo para predecir, no para seguir entrenando
    model = tf.keras.models.load_model(MODELS_DIR / f"{experiment}.keras", compile = False)
    names = load_class_names()

    # Se piden fotos hasta que se deje la ruta vacía
    while True:
        path = input("\nRuta de la foto, enter para terminar: ").strip()
        if path == "":
            break

        path = Path(path)
        if not path.exists():
            print("No existe ese archivo, intenta de nuevo")
            continue

        original, image = load_image(path)
        predicted = predict_mask(model, image, original.shape)
        real = find_real_mask(path)

        # Porcentaje de la foto que ocupa cada clase detectada, el nombre usa class_id + 1 porque la clase 0 se ignoró
        classes, counts = detected_classes(predicted, LEGEND_CLASSES)
        for class_id, count in zip(classes, counts):
            print(f"{names[class_id + 1]}: {count / predicted.size * 100:.1f}%")

        if real is not None:
            accuracy, miou = image_metrics(real, predicted)
            print(f"Con máscara real: exactitud {accuracy:.3f}, mIoU: {miou:.3f}")
        else:
            print("Sin máscara real, solo se muestra la predicción")

        output_file = output_dir / f"{path.stem}.png"
        save_figure(original, predicted, real, names, output_file)
        print (f"Figura guardada en {output_file}")

if __name__ == "__main__":
    main()