''' Exporta un modelo entrenado sin el estado del optimizador para usarlo en las predicciones y en la interfaz '''

import tensorflow as tf

from config import MODELS_DIR


def main():
    ''' Pide el nombre de un modelo entrenado y lo guarda como <nombre>_final.keras sin el optimizador '''

    experiment = input("Ingrese el nombre del modelo a exportar: ").strip()

    # Se vuelve a pedir el nombre hasta que exista el modelo en models/
    while not (MODELS_DIR / f"{experiment}.keras").exists():
        print(f"No existe models/{experiment}.keras, intenta de nuevo")
        experiment = input("Ingrese el nombre del modelo a exportar: ").strip()

    source = MODELS_DIR / f"{experiment}.keras"
    target = MODELS_DIR / f"{experiment}_final.keras"

    # Con compile = False no se carga el optimizador, solo la arquitectura y los pesos
    model = tf.keras.models.load_model(source, compile=False)

    # Al guardar un modelo sin compilar el archivo ya no incluye el estado de Adam, que solo sirve para seguir entrenando
    model.save(target)

    # stat().st_size da el tamaño del archivo en bytes
    print(f"{source.name}: {source.stat().st_size / 1024 ** 2:.1f} MB")
    print(f"{target.name}: {target.stat().st_size / 1024 ** 2:.1f} MB")
    print(f"Modelo exportado en {target}")


if __name__ == "__main__":
    main()