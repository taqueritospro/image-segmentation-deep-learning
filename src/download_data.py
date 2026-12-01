''' Descarga ADE20K (SceneParse150) y lo deja en data/ con la estructura que usan los demás scripts '''

import shutil
import urllib.request
import zipfile

from config import ANNOTATIONS_DIR, CLASS_INFO_FILE, DATA_DIR, DATASET_URL, EXPECTED_COUNTS, IMAGES_DIR

ZIP_PATH = DATA_DIR / "ADEChallengeData2016.zip"

# Carpeta que se crea al descomprimir el zip

ZIP_FOLDER = DATA_DIR / "ADEChallengeData2016"


def download_and_extract():
    ''' Descarga el zip, lo descomprime y mueve su contenido a data/'''

    print(f"Descargando {DATASET_URL}, pesa alrededor de 1 GB")
    urllib.request.urlretrieve(DATASET_URL, ZIP_PATH)

    print(f"Descomprimiendo {ZIP_PATH}")
    with zipfile.ZipFile(ZIP_PATH) as zip_file:
        zip_file.extractall(DATA_DIR)

    # El zip trae todo dentro de una carpeta
    # así que su contenido se mueve directo a data/

    for item in ZIP_FOLDER.iterdir():
        shutil.move(item, DATA_DIR / item.name)
    ZIP_FOLDER.rmdir()

    # El zip se borra
    ZIP_PATH.unlink()

def verify_counts():
    ''' Revisa que cada conjunto tenga el número de imágenes y máscaras esperdado '''

    for split in EXPECTED_COUNTS:
        images = len(list((IMAGES_DIR / split).glob('*.jpg')))
        masks = len(list((ANNOTATIONS_DIR / split).glob('*.png')))

        print(f'{split}: {images} imágenes y {masks} máscaras')
        print(f'Se esperaban {EXPECTED_COUNTS[split]}')

def main():
    ''' Descarga el dataset solo si todavía no está en data/ y después lo verifica'''

    DATA_DIR.mkdir(exist_ok=True)

    if IMAGES_DIR.exists() and ANNOTATIONS_DIR.exists() and CLASS_INFO_FILE.exists():
        print('El dataset ya está en data/, no se descarga de nuevo')

    else:
        download_and_extract()

    verify_counts()

if __name__ == '__main__':
    main()