''' Explora ADE20K que verifica los archivos, mide las imágenes y calcula la distribución de clases '''

import matplotlib

# Las gráficas se guardan como archivos
matplotlib.use('Agg')

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image

from config import ANNOTATIONS_DIR, CLASS_INFO_FILE, IMAGES_DIR, IMG_SIZE, NUM_CLASSES, RESULTS_DIR, SPLITS

OUTPUT_DIR = RESULTS_DIR / "exploracion"
SPLIT_NAMES = {"training": "entrenamiento", "validation": "validacion"}
BAR_COLOR = "#2a78d6"

# Letra serif de 8 pts para que coincida con la fuente del paper
plt.rcParams["font.family"] = "serif"
plt.rcParams["font.serif"] = ["Times New Roman", "Liberation Serif"]
plt.rcParams["font.size"] = 8

def load_class_names():
    ''' Lee los nombres de las 150 clases del archivo que trae el dataset '''

    names = {0: "sin etiqueta"}

    with open(CLASS_INFO_FILE, encoding="utf-8") as file:
        lines = file.readlines()

    for line in lines[1: NUM_CLASSES + 1]:
        columns = line.strip().split("\t")

        # La última columna trae el nombre con sus sinónimos separados
        # por comas y se usa el primero
        names[int(columns[0])] = columns[-1].split(",")[0]

    return names

def analyze_split(split):
    ''' Revisa cada imagen con su máscara, mide su tamaño y cuenta los píxeles de cada clase '''

    image_paths = sorted((IMAGES_DIR/split).glob("*.jpg"))

    widths = []
    heights = []
    without_mask = 0
    size_mismatch = 0
    out_of_range = 0
    not_rgb = 0

    # La posición c de cada arreglo guarda los datos de la clase c, de la 0 a la 150
    pixel_counts = np.zeros(NUM_CLASSES + 1)
    image_counts = np.zeros(NUM_CLASSES + 1)

    for index, image_path in enumerate(image_paths, start = 1):

        # La máscara tiene el mismo nombre que la imagen pero con extensión .png
        mask_path = ANNOTATIONS_DIR / split / (image_path.stem + ".png")

        if not mask_path.exists():
            without_mask += 1
            continue

        with Image.open(image_path) as image:
            width, height = image.size

            # Las imágenes en escala de grises tienen modelo "L" en lugar de "RGB"
            if image.mode != "RGB":
                not_rgb += 1

        widths.append(width)
        heights.append(height)

        with Image.open(mask_path) as mask_file:
            mask = np.array(mask_file)

            # La máscara debe medir lo mismo que la imagen para que cada píxel tenga su clase
            if mask.shape != (height, width):
                size_mismatch += 1

            # Valores mayores a 150 no corresponden a ninguna clase
            if mask.max() > NUM_CLASSES:
                out_of_range += 1
                continue

            # bincount cuenta cuántas veces aparece cada número del 0 al 150 en la máscara
            counts = np.bincount(mask.flatten(), minlength = NUM_CLASSES + 1)
            pixel_counts += counts

            # Se suma 1 a cada clase que tiene al menos un píxel en esta imagen
            image_counts += counts > 0

            if index % 2000 == 0:
                print(f" {index} de {len(image_paths)} imágenes revisadas")

    return {
        "images": len(image_paths),
        "without_mask": without_mask,
        "size_mismatch": size_mismatch,
        "out_of_range": out_of_range,
        "not_rgb": not_rgb,
        "widths": np.array(widths),
        "heights": np.array(heights),
        "pixel_counts": pixel_counts,
        "image_counts": image_counts
    }

def save_summary(stats):
    ''' Guarda en un CSV el resumen de archivos y tamaños de cada conjunto '''

    rows = []
    for split in SPLITS:
        s = stats[split]
        rows.append({
            "conjunto": SPLIT_NAMES[split],
            "imagenes": s["images"],
            "imagenes_sin_mascara": s["without_mask"],
            "mascaras_de_tamano_distinto": s["size_mismatch"],
            "mascaras_con_valores_mayores_a_150": s["out_of_range"],
            "imagenes_que_no_son_rgb": s["not_rgb"],
            "ancho_min": s["widths"].min(),
            "ancho_mediana": np.median(s["widths"]),
            "ancho_max": s["widths"].max(),
            "alto_min": s["heights"].min(),
            "alto_mediana": np.median(s["heights"]),
            "alto_max": s["heights"].max()
        })

    # utf-8-sig hace que el csv se muestre bien con acentos
    pd.DataFrame(rows).to_csv(OUTPUT_DIR / "resumen.csv", index = False, encoding = "utf-8-sig")

def save_class_distribution(stats, names):
    ''' Guarda en un CSV el porcentaje de píxeles y de imágenes de cada clase en cada conjunto '''

    table = pd.DataFrame()
    table["id"] = range(NUM_CLASSES + 1)
    table["nombre"] = [names[c] for c in range(NUM_CLASSES + 1)]

    for split in SPLITS:
        s = stats[split]
        pixel_pct = s["pixel_counts"] / s["pixel_counts"].sum() * 100
        image_pct = s["image_counts"] / len(s["widths"]) * 100
        table["pct_pixeles_" + SPLIT_NAMES[split]] = np.round(pixel_pct, 4)
        table["pct_imagenes_" + SPLIT_NAMES[split]] = np.round(image_pct, 2)

    table.to_csv(OUTPUT_DIR / "distribucion_clases.csv", index = False, encoding = "utf-8-sig")

    return table

def plot_class_frequency(classes):
    ''' Grafica el porcentaje de píxeles de las 150 clases ordenadas de más a menos frecuencia '''

    fig, ax = plt.subplots(figsize = (3.5, 2.4))
    ax.bar(range(1, len(classes) + 1), classes["pct_pixeles_entrenamiento"], color = BAR_COLOR)

    # Escala logarítmica porque las clases van de más del 15% a menos del 0.1%
    ax.set_yscale("log")
    ax.set_xlabel("Clases ordenadas de más a menos frecuente")
    ax.set_ylabel("Porcentaje de píxeles (escala logarítmica)")
    fig.savefig(OUTPUT_DIR / "frecuencia_clases.png", dpi = 300, bbox_inches = "tight")
    plt.close(fig)

def plot_extreme_classes(classes):
    ''' Grafica las 15 clases con más píxeles y las 15 con menos '''

    # barh dibuja la primera fila abajo, por eso se ordenan de menor a mayor
    # para que la más grande quede arriba
    top = classes.head(15).sort_values("pct_pixeles_entrenamiento")
    bottom = classes.tail(15).sort_values("pct_pixeles_entrenamiento")

    fig, axes = plt.subplots(1, 2, figsize = (7.16, 2.8))
    axes[0].barh(top["nombre"], top["pct_pixeles_entrenamiento"], color = BAR_COLOR)
    axes[0].set_title("Más frecuentes")
    axes[0].set_xlabel("Porcentaje de píxeles")
    axes[1].barh(bottom["nombre"], bottom["pct_pixeles_entrenamiento"], color = BAR_COLOR)
    axes[1].set_title("Menos frecuentes")
    axes[1].set_xlabel("Porcentaje de píxeles")

    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "clases_extremos.png", dpi = 300, bbox_inches = "tight")
    plt.close(fig)

def plot_image_sizes(widths, heights):
    ''' Grafica la distribución del ancho y el alto de las imágenes junto al tamaño de entrada del modelo '''

    fig, axes = plt.subplots(1,2, figsize = (7.16, 2.2), sharey = True)

    axes[0].hist(widths, bins = 50, color = BAR_COLOR)
    axes[0].set_xlabel("Ancho (píxeles)")
    axes[0].set_ylabel("Número de imágenes")

    axes[1].hist(heights, bins = 50, color = BAR_COLOR)
    axes[1].set_xlabel("Alto (píxeles)")

    # Línea punteada en el tamaño al que se redimensionan las imágenes para el modelo
    for ax in axes:
        ax.axvline(IMG_SIZE, color = "black", linestyle = "--", label = f"Entrada al modelo {IMG_SIZE}")
        ax.legend()

    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "tamanos_imagenes.png", dpi = 300, bbox_inches = "tight")
    plt.close(fig)

def print_findings(stats, table, classes):
    ''' Imprime en consola los hallazgos principales que se reportan en el paper '''

    for split in SPLITS:
        s = stats[split]
        print(f"\nConjunto de {SPLIT_NAMES[split]}:")
        print(f" Imágenes: {s['images']}, sin máscara: {s['without_mask']}")
        print(f" Máscaras de tamaño distinto a su imagen: {s['size_mismatch']}")
        print(f" Máscaras con valores mayores a 150: {s['out_of_range']}")
        print(f" Imágenes que no son RGB: {s['not_rgb']}")
        print(f" Ancho de {s['widths'].min()} a {s['widths'].max()}, mediana {np.median(s['widths'])}")
        print(f" Alto de {s['heights'].min()} a {s['heights'].max()}, mediana {np.median(s['heights'])}")
        print(f" Píxeles sin etiqueta, clase 0: {table.loc[0, 'pct_pixeles_' + SPLIT_NAMES[split]]:.2f}%")

    print("\nClases con más píxeles en entrenamiento:")
    print(classes.head(5)[["nombre", "pct_pixeles_entrenamiento", "pct_imagenes_entrenamiento"]].to_string(index = False))

    print("Clases con menos píxeles en entrenamiento:")
    print(classes.tail(5)[["nombre", "pct_pixeles_entrenamiento", "pct_imagenes_entrenamiento"]].to_string(index = False))

    pixels = classes["pct_pixeles_entrenamiento"]
    print(f"\nLas 5 clases más frecuentes ocupan el {pixels.head(5).sum():.2f}% de los píxeles")
    print(f"Clases con menos del 0.1% de los píxeles: {(pixels < 0.1).sum()}")
    print(f"La clase más frecuente tiene {pixels.iloc[0] / pixels.iloc[-1]:.0f} veces más píxeles que la menos frecuente")

    # Correlación entre los porcentajes de entrenamiento y validación en escala logarítmica
    correlation = np.corrcoef(np.log10(classes["pct_pixeles_entrenamiento"]), np.log10(classes["pct_pixeles_validacion"]))[0, 1]
    print(f"Correlación de la distribución de clases entre entrenamiento y validación: {correlation:.2f}")

def main():
    ''' Ejecuta la exploración completa y guarda los resultados en results/exploracion/ '''
    
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    names = load_class_names()

    stats = {}
    for split in SPLITS:
        print(f"Analizando {SPLIT_NAMES[split]}...")
        stats[split] = analyze_split(split)

    save_summary(stats)
    table = save_class_distribution(stats, names)

    # Las gráficas y los hallazgos usan las 150 clases sin la clase 0, ordenadas de más a menos frecuente
    classes = table[table["id"] > 0].sort_values("pct_pixeles_entrenamiento", ascending=False)

    plot_class_frequency(classes)
    plot_extreme_classes(classes)
    plot_image_sizes(stats["training"]["widths"], stats["training"]["heights"])
    print_findings(stats, table, classes)

    print(f"\nResultados guardados en {OUTPUT_DIR}")

if __name__ == "__main__":
    main()