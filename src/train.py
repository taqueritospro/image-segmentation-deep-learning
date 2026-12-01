''' Entrena una U-Net desde cero y guarda el modelo, su historial, sus curvas y su fila en la tabla de experimentos '''

import time
import matplotlib

# Backend sin ventana, sólo se guardan las gráficas como archivo
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd
import tensorflow as tf

from config import BATCH_SIZE, IMG_SIZE, MODELS_DIR, NUM_CLASSES, RESULTS_DIR, SEED
from data import get_datasets

def ask_text(message):
    ''' Pide un texto y lo vuelve a pedir si se deja vacío '''

    while True:
        text = input(message).strip()
        if text != "":
            return text
        print("No puede quedar vacío, intenta de nuevo")


def ask_number(message, number_type):
    ''' Pide un número mayor a 0 del tipo indicado (int o float) y lo vuelve a pedir si no es válido '''

    while True:

        # Si lo que se escribió no se puede convertir a número, int o float lanzan ValueError
        try:
            number = number_type(input(message))
        except ValueError:
            print("Eso no es un número válido, intenta de nuevo")
            continue

        if number > 0:
            return number
        print("Tiene que ser mayor a 0, intenta de nuevo")


def ask_yes_no(message):
    ''' Pide una respuesta s o n y regresa True o False '''

    while True:
        answer = input(message).strip().lower()
        if answer == "s" or answer == "n":
            return answer == "s"
        print("Responde s o n")

# Datos del experimento
EXPERIMENT = ask_text("\nIngrese el nombre del modelo: \n")

# Si ya existe un modelo con ese nombre se pide otro para no sobrescribir un entrenamiento anterior
while (MODELS_DIR / f"{EXPERIMENT}.keras").exists():
    print(f"Ya existe models/{EXPERIMENT}.keras, usa otro nombre")
    EXPERIMENT = ask_text("\nIngrese el nombre del modelo: \n")

DESCRIPTION = ask_text("\nIngrese una descripción para el modelo:\n")
EPOCHS = ask_number("\nIngrese las épocas de entrenamiento: \n", int)
LEARNING_RATE = ask_number("\nIngrese el learning rate (alpha): \n", float)
BASE_FILTERS = 32
DEPTH = 4
DROPOUT = False
AUGMENT = ask_yes_no("\n¿Usar data augmentation? (s/n): \n")

EXPERIMENTS_DIR = RESULTS_DIR / "experimentos"
TABLE_FILE = EXPERIMENTS_DIR / "tabla_experimentos.csv"

# Letra serif de 8 puntos para que coincida con la fuente del paper, si no está Times New Roman usa Liberation Serif
plt.rcParams["font.family"] = "serif"
plt.rcParams["font.serif"] = ["Times New Roman", "Liberation Serif"]
plt.rcParams["font.size"] = 8

def conv_block(filters):
    ''' Dos Conv2D de 3x3 cada una con batch normalization y ReLU '''

    block = tf.keras.Sequential()
    for _ in range(2):

        # La convolución no lleva sesgo porque batch normalization ya agrega su propio desplazamiento
        block.add(tf.keras.layers.Conv2D(filters, 3, padding = "same", use_bias = False))
        block.add(tf.keras.layers.BatchNormalization())
        block.add(tf.keras.layers.ReLU())

    return block

def upsample(filters, size, apply_dropout = False):
    ''' Duplica el tamaño de la imagen con Conv2DTranspose '''

    block = tf.keras.Sequential()
    block.add(tf.keras.layers.Conv2DTranspose(filters, size, strides = 2, padding = "same", use_bias = False))
    block.add(tf.keras.layers.BatchNormalization())

    if apply_dropout:
        block.add(tf.keras.layers.Dropout(0.5))

    block.add(tf.keras.layers.ReLU())
    return block

def unet_model(output_channels):
    ''' U-Net con un codificador de bloques convolucionales y un decodificador con skip connections '''

    inputs = tf.keras.layers.Input(shape = [IMG_SIZE, IMG_SIZE, 3])

    # Codificador donde en cada nivel se duplican los filtros (32, 64, 128 y 256)
    down_stack = []
    for level in range(DEPTH):
        down_stack.append(conv_block(BASE_FILTERS * 2 ** level))

    # Decodificador que recorre los niveles al revés (256, 128, 64, 32)
    up_stack = []
    merge_stack = []
    for level in reversed(range(DEPTH)):
        up_stack.append(upsample(BASE_FILTERS * 2 ** level, 3, DROPOUT))
    for level in reversed(range(DEPTH)):
        merge_stack.append(conv_block(BASE_FILTERS * 2 ** level))

    # Se guarda la salida de cada nivel del codificador para las skip connections y se reduce la imagen a la mitad
    x = inputs
    skips = []
    for down in down_stack:
        x = down(x)
        skips.append(x)
        x = tf.keras.layers.MaxPooling2D()(x)

    # Nivel más profundo 16x16 con 512 filtros
    x = conv_block(BASE_FILTERS * 2 ** DEPTH)(x)

    # Las skip connections se usan de la más profunda a la menos profunda
    skips = skips[::-1]

    # Se duplica el tamaño, se concatena con el nivel correspondiente del codificador y se combinan con dos Conv2D
    for i in range(DEPTH):
        x = up_stack[i](x)
        x = tf.keras.layers.Concatenate()([x, skips[i]])
        x = merge_stack[i](x)

    # Una salida por clase en cada píxel, se deja en float32 aunque se use precisión mixta para que la pérdida sea estable
    outputs = tf.keras.layers.Conv2D(output_channels, 1, dtype = "float32")(x)
    return tf.keras.Model(inputs = inputs, outputs = outputs)

def plot_curves(history, output_file):
    ''' Grafica la loss y el mIoU de entrenamiento y validación por época '''

    fig, axes = plt.subplots(1, 2, figsize = (7.16, 2.4))

    # La línea continua es entrenamiento y la punteada es validación
    axes[0].plot(history["loss"], color="#2a78d6", label="Entrenamiento")
    axes[0].plot(history["val_loss"], color="#eb6834", linestyle="--", label="Validación")
    axes[0].set_xlabel("Época")
    axes[0].set_ylabel("Loss (entropía cruzada)")
    axes[0].legend()

    axes[1].plot(history["miou"], color="#2a78d6", label="Entrenamiento")
    axes[1].plot(history["val_miou"], color="#eb6834", linestyle="--", label="Validación")
    axes[1].set_xlabel("Época")
    axes[1].set_ylabel("mIoU")
    axes[1].legend()

    fig.tight_layout()
    fig.savefig(output_file, dpi=300, bbox_inches="tight")
    plt.close(fig)

def save_table_row(history, minutes):
    ''' Agrega a la tabla de experimentos los resultados de la mejor época según el mIoU de validación '''

    # idxmax regresa la época con el mIoU de validación más alto
    best = history["val_miou"].idxmax()

    row = pd.DataFrame([{
        "experimento": EXPERIMENT,
        "descripcion": DESCRIPTION,
        "epocas": EPOCHS,
        "tasa_aprendizaje": LEARNING_RATE,
        "filtros_iniciales": BASE_FILTERS,
        "niveles": DEPTH,
        "dropout": DROPOUT,
        "augmentation": AUGMENT,
        "batch": BATCH_SIZE,
        "mejor_epoca": best,
        "loss_entrenamiento": round(history.loc[best, "loss"], 4),
        "loss_validacion": round(history.loc[best, "val_loss"], 4),
        "exactitud_entrenamiento": round(history.loc[best, "exactitud"], 4),
        "exactitud_validacion": round(history.loc[best, "val_exactitud"], 4),
        "miou_entrenamiento": round(history.loc[best, "miou"], 4),
        "miou_validacion": round(history.loc[best, "val_miou"], 4),
        "minutos": round(minutes, 1),
    }])

    # Si la tabla ya existe la fila nueva se agrega al final
    if TABLE_FILE.exists():
        table = pd.read_csv(TABLE_FILE, encoding = "utf-8-sig")
        row = pd.concat([table, row], ignore_index = True)

    row.to_csv(TABLE_FILE, index = False, encoding = "utf-8-sig")
    return best

def main():
    ''' Entrena el modelo y guarda el mejor modelo según el mIoU de validación y registra sus resultados '''

    output_dir = EXPERIMENTS_DIR / EXPERIMENT
    output_dir.mkdir(parents = True, exist_ok = True)
    MODELS_DIR.mkdir(parents = True, exist_ok = True)

    # Semilla fija para que los pesos iniciales y el orden de los datos sean reproducibles
    tf.keras.utils.set_random_seed(SEED)

    # La precisión mixta calcula en 16 bits donde es seguro, ocupa menos memoria de la GPU y casi duplica la velocidad
    tf.keras.mixed_precision.set_global_policy("mixed_float16")

    # El conjunto de prueba no se usa al entrenar, se queda en _ y se evalúa después con evaluate.py
    train_batches, val_batches, _ = get_datasets(augment = AUGMENT)

    model = unet_model(output_channels = NUM_CLASSES)

    # Las métricas van en weighted_metrics para que usen los pesos por píxel y no cuenten la clase 0
    model.compile(
        optimizer = tf.keras.optimizers.Adam(LEARNING_RATE),
        loss = tf.keras.losses.SparseCategoricalCrossentropy(from_logits = True),
        weighted_metrics = [
            tf.keras.metrics.SparseCategoricalAccuracy(name = "exactitud"),
            tf.keras.metrics.MeanIoU(num_classes = NUM_CLASSES, sparse_y_pred = False, name = "miou"),
        ],
    )
    print(f"Modelo {EXPERIMENT}: {model.count_params():,} parámetros")

    # Solo se guarda el modelo cuando mejora el mIoU de validación
    checkpoint = tf.keras.callbacks.ModelCheckpoint(str(MODELS_DIR / f"{EXPERIMENT}.keras"), monitor = "val_miou", mode = "max", save_best_only = True, verbose = 1)

    # El historial se escribe al terminar cada época, así no se pierde si el entrenamiento se interrumpe
    logger = tf.keras.callbacks.CSVLogger(str(output_dir / "historial.csv"))

    # verbose = 2 imprime una línea por época
    start = time.perf_counter()
    model_history = model.fit(train_batches, validation_data = val_batches, epochs = EPOCHS, callbacks = [checkpoint, logger], verbose = 2)
    minutes = (time.perf_counter() - start) / 60

    # El historial pasa a un DataFrame como en el notebook de Fashion MNIST, con las épocas numeradas desde 1
    history = pd.DataFrame(model_history.history)
    history.index = history.index + 1

    plot_curves(history, output_dir / "curvas.png")
    best = save_table_row(history, minutes)

    print(f"\nMejor época: {best}, mIoU de validación {history.loc[best, 'val_miou']:.4f}")
    print(f"Modelo guardado en {MODELS_DIR / f'{EXPERIMENT}.keras'}")
    print(f"Historial y curvas en {output_dir}")
    print(f"Fila agregada a {TABLE_FILE}")

if __name__ == "__main__":
    main()