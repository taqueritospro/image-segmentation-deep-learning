''' Evalúa un modelo en validación y prueba con métricas generales, IoU de cada clase y su relación con la frecuencia de la clase '''

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import tensorflow as tf

from config import MODELS_DIR, NUM_CLASSES, RESULTS_DIR
from data import get_datasets
from explore_data import load_class_names

EXPLORATION_FILE = RESULTS_DIR / "exploracion" / "distribucion_clases.csv"

def evaluate_dataset(model, dataset):
    ''' Recorre un conjunto, calcula su loss y arma la matriz de confusión sin contar los píxeles con peso 0 '''

    # La fila es la clase real y la columna la clase predicha
    confusion = np.zeros((NUM_CLASSES, NUM_CLASSES), dtype = np.int64)

    # reduction = None regresa la loss de cada píxel en lugar del promedio
    loss_function = tf.keras.losses.SparseCategoricalCrossentropy(from_logits = True, reduction = None)
    loss_sum = 0.0
    pixel_count = 0

    for images, masks, weights in dataset:
        logits = model(images, training = False)

        # La clase predicha de cada píxel es la de mayor calificación
        predicted = tf.argmax(logits, axis = -1)

        # Suma del loss de los píxeles con peso 1 entre todos los píxeles
        pixel_loss = loss_function(masks, logits).numpy()
        loss_sum += float(np.sum(pixel_loss * weights.numpy()))
        pixel_count += weights.numpy().size

        # confusion_matrix cuenta cada par (clase real vs clase predicha) con peso 0 en el píxel no cuenta
        confusion += tf.math.confusion_matrix(
            tf.reshape(masks, [-1]),
            tf.reshape(predicted, [-1]),
            num_classes = NUM_CLASSES,
            weights = tf.reshape(weights, [-1]),
        ).numpy()

    return confusion, loss_sum / pixel_count

def metrics_from_confusion(confusion):
    ''' Calcula la exactitud por píxel, el IoU de cada clase y el mIoU a partir de la matriz de confusión '''

    # La diagonal son los píxeles bien clasificados de cada clase
    true_positives = np.diag(confusion)

    # Suma de la columna menos la diagonal, píxeles que se predijeron de esa clase pero eran de otra
    false_positives = confusion.sum(axis=0) - true_positives

    # Suma de la fila menos la diagonal, píxeles de esa clase que se predijeron como otra
    false_negatives = confusion.sum(axis=1) - true_positives

    accuracy = true_positives.sum() / confusion.sum()

    # IoU = intersección entre unión
    union = true_positives + false_positives + false_negatives
    iou = np.zeros(NUM_CLASSES)
    
    for c in range(NUM_CLASSES):
        if union[c] > 0:
            iou[c] = true_positives[c] / union[c]
        else:

            # La clase no aparece ni se predice, no se puede calcular y no cuenta en el promedio
            iou[c] = np.nan

    # nanmean promedia ignorando los NaN
    miou = np.nanmean(iou)
    
    return accuracy, iou, miou


def plot_iou_vs_frequency(table, output_file):
    ''' Grafica el IoU de cada clase en prueba vs el porcentaje de píxeles que ocupa en entrenamiento '''

    plt.rcParams["font.family"] = "serif"
    plt.rcParams["font.serif"] = ["Times New Roman", "Liberation Serif"]
    plt.rcParams["font.size"] = 8

    fig, ax = plt.subplots(figsize=(3.5, 2.6))
    ax.scatter(table["pct_pixeles_entrenamiento"], table["iou_prueba"], s=10, color="#2a78d6")

    # Escala logarítmica porque las clases van de más del 15% a menos del 0.1% de los píxeles
    ax.set_xscale("log")
    ax.set_xlabel("Porcentaje de píxeles en entrenamiento (escala logarítmica)")
    ax.set_ylabel("IoU en prueba")
    fig.savefig(output_file, dpi=300, bbox_inches="tight")
    plt.close(fig)


def main():
    ''' Evalúa el modelo indicado y guarda sus métricas en results/evaluacion/ '''

    experiment = input("Ingrese el nombre del modelo a evaluar: ").strip()

    # Se vuelve a pedir el nombre hasta que exista el modelo en models/
    while not (MODELS_DIR / f"{experiment}.keras").exists():
        print(f"No existe models/{experiment}.keras, intenta de nuevo")
        experiment = input("Ingrese el nombre del modelo a evaluar: ").strip()

    output_dir = RESULTS_DIR / "evaluacion" / experiment
    output_dir.mkdir(parents=True, exist_ok=True)

    # compile = False porque solo se necesita el modelo para predecir, no para seguir entrenando
    model = tf.keras.models.load_model(MODELS_DIR / f"{experiment}.keras", compile = False)

    # El conjunto de entrenamiento no se evalúa, se queda en _
    _, val_batches, test_batches = get_datasets()

    names = load_class_names()
    summary = []
    iou_by_set = {}

    for name, dataset in [("validacion", val_batches), ("prueba", test_batches)]:
        print(f"Evaluando {name}...")
        confusion, loss = evaluate_dataset(model, dataset)
        accuracy, iou, miou = metrics_from_confusion(confusion)

        summary.append({
            "conjunto": name,
            "loss": round(loss, 4),
            "exactitud": round(accuracy, 4),
            "miou": round(miou, 4),
            "clases_con_iou_0": int(np.sum(iou == 0)),
            "clases_con_iou_mayor_a_0.5": int(np.sum(iou > 0.5)),
        })
        iou_by_set[name] = np.round(iou, 4)

    summary = pd.DataFrame(summary)
    summary.to_csv(output_dir / "metricas.csv", index = False, encoding = "utf-8-sig")

    # La clase k del modelo corresponde a la clase k + 1 del dataset, porque la clase 0 se ignoró
    table = pd.DataFrame()
    table["id_dataset"] = range(1, NUM_CLASSES + 1)
    table["nombre"] = [names[c] for c in range(1, NUM_CLASSES + 1)]
    table["iou_validacion"] = iou_by_set["validacion"]
    table["iou_prueba"] = iou_by_set["prueba"]

    # Se agrega el porcentaje de píxeles de cada clase que calculó explore_data.py para comparar frecuencia contra IoU
    frequency = pd.read_csv(EXPLORATION_FILE, encoding = "utf-8-sig")
    table["pct_pixeles_entrenamiento"] = frequency["pct_pixeles_entrenamiento"][1:].values

    plot_iou_vs_frequency(table, output_dir / "iou_vs_frecuencia.png")

    table = table.sort_values("iou_prueba", ascending=False)
    table.to_csv(output_dir / "iou_por_clase.csv", index = False, encoding = "utf-8-sig")

    print(f"\nModelo {experiment}")
    print(summary.to_string(index = False))
    print("\nClases con mayor IoU en prueba:")
    print(table.head(10)[["nombre", "iou_validacion", "iou_prueba"]].to_string(index = False))
    print("\nClases con menor IoU en prueba:")
    print(table.tail(10)[["nombre", "iou_validacion", "iou_prueba"]].to_string(index = False))

    # Correlación de Spearman, usa el orden de las clases y no sus valores, indica si las más frecuentes tienden a tener mejor IoU
    correlation = table["pct_pixeles_entrenamiento"].corr(table["iou_prueba"], method="spearman")
    print(f"\nCorrelación entre frecuencia de la clase e IoU en prueba: {correlation:.2f}")

    print(f"\nResultados guardados en {output_dir}")


if __name__ == "__main__":
    main()
