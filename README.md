# Semantic Scene Segmentation with U-Net

Deep learning course project (SMA0401C Learning and AI subcompetency).

The goal is to train a deep learning model that assigns each pixel of an image to one of 150 classes, such as sky, wall, tree, person, road or car. It uses a U-Net architecture trained from scratch with TensorFlow and Keras, and the methods used to improve it are documented in a paper.

## Dataset

The project uses ADE20K in its Scene Parsing Benchmark version, known as SceneParse150. It has 20,210 training images and 2,000 validation images with their masks, 150 classes, and both indoor and outdoor scenes.

Official page: http://sceneparsing.csail.mit.edu/

The dataset is not included in this repository. Its images are released only for non-commercial, research and educational use. The terms of use are at https://github.com/CSAILVision/ADE20K#terms

### Download

From the repository root, with the environment active:

```bash
python src/download_data.py
```

The script downloads the official zip (about 1 GB), extracts it into `data/`, deletes the zip, and checks that all 20,210 training images and 2,000 validation images have their masks. If the dataset is already in `data/`, it only runs the check.

### Exploration

```bash
python src/explore_data.py
```

Checks that every image has a mask of the same size, measures the images and computes the class distribution. The results are saved in `results/exploracion/`.

### Data split

The annotations of the official test set are not public. For that reason, the official training set is split into training and validation with a fixed seed, and the 2,000 official validation images are used as the test set.

## Requirements

- Linux. The project was developed on Fedora 45 (previously Fedora 44).
- Python 3.13.
- An NVIDIA GPU with its driver installed. It's optional, but training is much slower without it.

## Installation

```bash
git clone https://github.com/taqueritospro/image-segmentation-deep-learning.git
cd image-segmentation-deep-learning
python3.13 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
```

To check that TensorFlow detects the GPU:

```bash
python -c "import tensorflow as tf; print(tf.config.list_physical_devices('GPU'))"
```

Without an NVIDIA GPU, install `tensorflow==2.21.0` instead of `tensorflow[and-cuda]`.

## Troubleshooting

### TensorFlow doesn't detect the GPU because of libcusolver.so.11

If the previous command returns an empty list and you see the warning `Cannot dlopen some GPU libraries`, TensorFlow's verbose log shows which library failed:

```bash
TF_CPP_MAX_VLOG_LEVEL=3 python -c "import tensorflow as tf; tf.config.list_physical_devices('GPU')" 2>&1 | grep -i "could not load"
```

When this was tested on Fedora 44 with TensorFlow 2.21.0, the only library that failed was `libcusolver.so.11`. Pip does install it inside `.venv`, but TensorFlow doesn't look for it there. The fix is to add the NVIDIA library folders to `LD_LIBRARY_PATH` every time the environment is activated:

```bash
cat >> .venv/bin/activate << 'EOF'

# CUDA libraries installed by pip: TensorFlow doesn't find libcusolver on its own
NVIDIA_LIBS=$(find "$VIRTUAL_ENV"/lib*/python3.13/site-packages/nvidia -maxdepth 2 -type d -name lib | paste -sd:)
export LD_LIBRARY_PATH="$NVIDIA_LIBS${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
EOF
```

The path uses `lib*` because some distributions create the environment in `lib` and others, like Fedora, in `lib64`. Then open a new terminal, activate the environment and check the GPU again.

### TensorFlow only uses part of the GPU memory

With its default settings, TensorFlow could only reserve 2,176 MB of the RTX 3050's 4 GB. With CUDA's `cuda_malloc_async` memory allocator it reached 3,648 MB, so training used that setting. To use it every time the environment is activated:

```bash
cat >> .venv/bin/activate << 'EOF'

# CUDA memory allocator, lets TensorFlow use more GPU memory
export TF_GPU_ALLOCATOR=cuda_malloc_async
EOF
```

## Repository structure

```
image-segmentation-deep-learning/
├── data/      # ADE20K is downloaded here; not committed
├── models/    # exported *_final.keras models; training checkpoints are not committed
├── src/       # download, data pipeline, model, training and evaluation
├── results/   # plots, metrics and experiment table
├── paper/     # project paper (PDF)
└── app/       # interface to generate predictions
```

## Usage

Run every command from the repository root with the environment active.

### Training

```bash
python src/train.py
```

The script asks for the experiment name, a description, the number of epochs, the learning rate and whether to use data augmentation. If a model with that name already exists, it asks for another name so a previous run isn't overwritten. The initial filters, U-Net levels and dropout stay as constants at the top of `src/train.py`. The best model by validation mIoU is saved in `models/<experiment>.keras`, the history and the loss and mIoU curves in `results/experimentos/<experiment>/`, and a row is added to `results/experimentos/tabla_experimentos.csv`.

Each 50-epoch training run takes about 4 hours on a 4 GB RTX 3050.

### Exporting the model

```bash
python src/export_model.py
```

Asks for the name of a trained model and saves it as `models/<experiment>_final.keras` without the Adam optimizer state, which is only needed to keep training. This takes the file from 165 MB to 33.3 MB, small enough to commit. Predictions and the interface use this exported model.

### Evaluation

```bash
python src/evaluate.py
```

Asks for the model name and evaluates it on the validation and test sets. It computes the loss, pixel accuracy, mIoU and per-class IoU, and compares each class's IoU with its frequency in training. Results are saved in `results/evaluacion/<experiment>/`.

### Predictions

```bash
python src/predict.py
```

Asks for the model name and then for the path of one photo at a time, until you leave it empty. For each photo it predicts the class of every pixel and saves a figure in `results/predicciones/<experiment>/` with the original photo, the predicted mask and the mask over the photo. If the photo comes from the dataset, it also shows the ground-truth mask. The console prints the detected classes and the percentage of the photo each one covers. The figures aren't committed because they may show ADE20K images.

### Interface

```bash
streamlit run app/app.py
```

Opens a local page at `http://localhost:8501` where you pick one of the exported models and upload a photo. It shows the original photo, the predicted mask, the mask over the photo, and the detected classes with the percentage of the photo each one covers. If the photo comes from the dataset, it also shows the ground-truth mask with its accuracy and mIoU.

### Environment checks

```bash
python src/data.py
python src/gpu_memory_probe.py
python src/gpu_benchmark.py --allocator async
```

- `data.py` checks the data pipeline and measures its speed with and without cache, plus the RAM it uses.
- `gpu_memory_probe.py` measures how much GPU memory TensorFlow can reserve with each memory setting.
- `gpu_benchmark.py` measures the time per step of a test U-Net with different batch sizes, filters and numeric precision. With `--allocator async` it uses the same memory allocator as training and saves the result in `results/gpu/benchmark_async.csv`.

## Results

| Experiment | Change | Validation mIoU | Test mIoU |
|---|---|---|---|
| v1 | Baseline U-Net trained from scratch | 0.144 | 0.144 |
| v2 | v1 with random horizontal flip | 0.160 | 0.166 |

Details of each experiment are in `results/experimentos/` and in the paper. The paper and the code comments are in Spanish.

## Project status

This is the final version of the project. The model can still be improved with these changes, each one changing a single thing from the previous one:

1. Dropout in the decoder and L2 regularization to keep reducing overfitting.
2. Class weights in the loss function to improve rare classes.
3. Training for more epochs, since v2's best epoch was its last one and it still had room to improve.
4. Transfer learning with a pretrained encoder, if the model trained from scratch stops improving.
5. A more polished HTML interface with a chat-style design. This doesn't improve the model, but it does improve the user experience.

## Dataset citation

B. Zhou, H. Zhao, X. Puig, S. Fidler, A. Barriuso and A. Torralba, "Scene Parsing through ADE20K Dataset", Proceedings of the IEEE Conference on Computer Vision and Pattern Recognition, 2017. MIT CSAIL.

```bibtex
@inproceedings{zhou2017scene,
  title     = {Scene Parsing through ADE20K Dataset},
  author    = {Zhou, Bolei and Zhao, Hang and Puig, Xavier and Fidler, Sanja and Barriuso, Adela and Torralba, Antonio},
  booktitle = {Proceedings of the IEEE Conference on Computer Vision and Pattern Recognition (CVPR)},
  year      = {2017}
}
```

## Author

Oswaldo Isaias Hernández Santes

## License

The code is released under the MIT license; see the LICENSE file. The ADE20K dataset keeps its own license and is not part of this repository.
