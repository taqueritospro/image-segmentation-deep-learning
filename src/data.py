''' Pipeline de datos que divide el dataset en entrenamiento, validación y prueba, también prepara los batches para el modelo '''

import resource
import time
from pathlib import Path
import numpy as np
import pandas as pd
import tensorflow as tf

from config import ANNOTATIONS_DIR, BATCH_SIZE, IMAGES_DIR, IMG_SIZE, RESULTS_DIR, SEED, SHUFFLE_BUFFER, VAL_FRACTION

SPLIT_FILE = RESULTS_DIR / "division_datos.csv"

def list_pairs(split):
    ''' Regresa la lista de pares (imagen, máscara) de un conjunto oficial del dataset, ordenada por nombre '''

    pairs = []
    for image_path in sorted((IMAGES_DIR / split).glob("*.jpg")):

        # La máscara tiene el mismo nombre que la imagen pero con extensión .png
        mask_path = ANNOTATIONS_DIR / split / (image_path.stem + ".png")
        pairs.append((str(image_path), str(mask_path)))

    return pairs

def split_data():
    ''' Divide el entrenamiento oficial en entrenamiento y validación y usa la validación oficial como prueba '''

    pairs = list_pairs("training")

    # Se revuelve el orden con la semilla fija para que la división sea siempre la misma
    order = np.random.default_rng(SEED).permutation(len(pairs))
    val_count = round(len(pairs) * VAL_FRACTION)

    train_pairs = []
    val_pairs = []

    for position, index in enumerate(order):

        # Las primeras posiciones de val_count del orden revuelto van a validación y el resto a entrenamiento
        if position < val_count:
            val_pairs.append(pairs[index])
        else:
            train_pairs.append(pairs[index])


    return{
        "entrenamiento": train_pairs,
        "validacion": val_pairs,
        "prueba": list_pairs("validation"),
    }

def save_split(splits):
    ''' Guarda en un CSV qué imagen quedó en cada conjunto para que la división sea reproducible '''

    rows = []
    for name in splits:
        for image_path, mask_path in splits[name]:
            rows.append({"conjunto": name, "imagen": Path(image_path).name})

    SPLIT_FILE.parent.mkdir(parents = True, exist_ok = True)
    pd.DataFrame(rows).to_csv(SPLIT_FILE, index = False, encoding = "utf-8-sig")

def load_pair(image_path, mask_path):
    ''' Lee una imagen y su máscara y las redimensiona a IMG_SIZE x IMG_SIZE '''

    # Se piden 3 canales para que las imágenes en escala de grises queden como RGB
    image = tf.io.decode_image(tf.io.read_file(image_path), channels = 3, expand_animations = False)
    mask = tf.io.decode_png(tf.io.read_file(mask_path), channels = 1)

    image = tf.image.resize(image, (IMG_SIZE, IMG_SIZE), method = "bilinear")
    mask = tf.image.resize(mask, (IMG_SIZE, IMG_SIZE), method = "nearest")

    # Se guardan como enteros de 8 bits para que la caché ocupe 4 veces menos que con decimales
    image = tf.cast(tf.clip_by_value(tf.round(image), 0, 255), tf.uint8)
    mask = tf.cast(mask[:, :, 0], tf.uint8)
    
    return image, mask

def prepare(image, mask):
    ''' Normaliza la imagen, ajusta las etiquetas y crea el peso de cada píxel '''

    image = tf.cast(image, tf.float32) / 255.0
    mask = tf.cast(mask, tf.int32)

    # Peso 0 para los píxeles de la clase 0 del dataset, así no cuentan en la pérdida ni en las métricas
    weights = tf.cast(mask > 0, tf.float32)

    # Las clases 1 a 150 pasan a 0 a 149, los píxeles de la clase 0 quedan en 0 pero con peso 0
    mask = tf.maximum(mask - 1, 0)

    return image, mask, weights

def random_flip(image, mask, weights):
    ''' Voltea horizontalmente la imagen, su máscara y sus pesos en la mitad de los casos '''

    # Un solo número aleatorio decide por los tres, así la máscara sigue correspondiendo a la imagen
    if tf.random.uniform(()) > 0.5:

        # El eje 1 es el ancho, así que invertirlo es el efecto espejo
        image = tf.reverse(image, axis = [1])
        mask = tf.reverse(mask, axis = [1])
        weights = tf.reverse(weights, axis = [1])

    return image, mask, weights

def make_dataset(pairs, training = False, augment = False, cache = False):
    ''' Arma el pipeline de un conjunto el cual es lectura, redimensión, caché, revoltura, normalización, data augmentation y batches '''

    image_paths = []
    mask_paths = []

    for image_path, mask_path in pairs:
        image_paths.append(image_path)
        mask_paths.append(mask_path)

    dataset = tf.data.Dataset.from_tensor_slices((image_paths, mask_paths))

    # Las imágenes se leen y redimensionan en paralelo usando varios núcleos del CPU
    dataset = dataset.map(load_pair, num_parallel_calls = tf.data.AUTOTUNE)

    # La caché guarda en RAM las imágenes ya redimensionadas, desde la segunda época ya no se leen del disco
    if cache:
        dataset = dataset.cache()

    # Solo el entrenamiento se revuleve y en cada época un orden distinto
    if training:
        dataset = dataset.shuffle(SHUFFLE_BUFFER, seed = SEED)

    dataset = dataset.map(prepare, num_parallel_calls = tf.data.AUTOTUNE)

    # El volteo va después de la caché para que en cada época salga distinto
    if augment:
        dataset = dataset.map(random_flip, num_parallel_calls = tf.data.AUTOTUNE)

    dataset = dataset.batch(BATCH_SIZE)

    # Mientras la GPU entrena con un batch el CPU ya prepara el siguiente
    return dataset.prefetch(tf.data.AUTOTUNE)

def get_datasets(augment = False):
    ''' Regresa los datasets de entrenamiento, validación y prueba, el data augmentation solo se aplica al entrenamiento '''

    splits = split_data()
    save_split(splits)

    # La prueba no usa caché porque solo se evalúa una vez
    train = make_dataset(splits["entrenamiento"], training = True, augment = augment, cache = True)
    val = make_dataset(splits["validacion"], cache = True)
    test = make_dataset(splits["prueba"])
    return train, val, test

def main():
    ''' Revisa el pipeline como el tamaño de los conjuntos, forma del batch, etiquetas, pesos, velocidad y RAM usada '''

    splits = split_data()
    save_split(splits)
    for name in splits:
        print(f"{name}: {len(splits[name])} imágenes")
    print(f"División guardada en {SPLIT_FILE}")

    train = make_dataset(splits["entrenamiento"], training = True, cache = True)

    # Primera época completa donde lee cada imagen del disco y llena la caché
    print("\nPrimera época sin caché")
    start = time.perf_counter()
    count = 0

    for images, masks, weights in train:

        # Del primer batch se revisa la forma, el rango de valores, las etiquetas y los pesos
        if count == 0:
            print(f"Imágenes: {images.shape}, valores entre {images.numpy().min():.2f} y {images.numpy().max():.2f}")
            print(f"Máscaras: {masks.shape}, etiquetas entre {masks.numpy().min()} y {masks.numpy().max()}")
            print(f"Pesos: {weights.shape}, valores {np.unique(weights.numpy())}")
            print(f"Píxeles con peso 0 en este batch: {np.mean(weights.numpy() == 0) * 100:.2f}%")

        count += images.shape[0]

    print(f" Velocidad sin caché: {count / (time.perf_counter() - start):.0f} imágenes por segundo")

    # Segunda época: las imágenes ya salen de la caché en RAM
    print("\nSegunda época con caché")
    start = time.perf_counter()
    count = 0
    for images, masks, weights in train:
        count += images.shape[0]

    print(f" Velocidad con caché: {count / (time.perf_counter() - start):.0f} imágenes por segundo")

    # ru_maxrss es la RAM máxima que ha usado este proceso, como en Linux se cuenta en kilobytes se divide entre 1024²
    ram_gb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024 ** 2
    print(f"\nRAM máxima usada por el proceso: {ram_gb:.1f} GB")

if __name__ == "__main__":
    main()