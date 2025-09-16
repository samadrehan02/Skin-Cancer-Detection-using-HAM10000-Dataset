Skin Cancer Detection on HAM10000
Multi-architecture classification of dermatoscopic images using DenseNet, AlexNet, and a custom Sequential CNN on the HAM10000 dataset. Includes automated data download via Kaggle, balanced training pipeline, rich evaluation, and side-by-side model comparison.

Highlights
Three models: DenseNet (light), AlexNet (adapted), Sequential CNN

Automated data prep from Kaggle, class balancing, augmentations

Comprehensive metrics: accuracy, precision, recall, F1, confusion matrix, ROC/PR curves

Reproducible training with seeds, checkpoints, and TensorBoard logs

Colab notebook and CLI scripts for quick runs

Dataset
HAM10000 (10,015 dermatoscopic images, 7 classes): akiec, bcc, bkl, df, mel, nv, vasc

Downloaded via Kaggle in the workflow; data is not stored in the repository

License: CC BY-NC 4.0. Non-commercial research/education use only

Citation:
Tschandl, P., Rosendahl, C., & Kittler, H. (2018). The HAM10000 dataset, a large collection of multi-source dermatoscopic images of common pigmented skin lesions. Scientific Data, 5, 180161.

Repository Structure
notebooks/

ham10000-colab.ipynb — end-to-end pipeline (Colab-ready)

src/

data/ — download and preprocessing

models/ — sequential_cnn.py, alexnet.py, densenet.py, base_model.py

training/ — trainer, callbacks

evaluation/ — metrics and visualizations

utils/ — config, logging

scripts/

download_data.py — dataset fetcher

train_all_models.py — trains and compares all models

results/ — saved models, plots, metrics (created at runtime)

docs/ — guides and model cards

requirements.txt, setup.py, .gitignore

Quick Start
1) Environment
bash
git clone https://github.com/<your-username>/skin-cancer-detection-ham10000.git
cd skin-cancer-detection-ham10000
python -m venv venv
source venv/bin/activate  # Windows: venv\Scripts\activate
pip install -r requirements.txt
2) Kaggle API
Create ~/.kaggle/kaggle.json with your Kaggle API key:

bash
mkdir -p ~/.kaggle
cp kaggle.json ~/.kaggle/
chmod 600 ~/.kaggle/kaggle.json
3) One-Command Training and Comparison
bash
python scripts/train_all_models.py
Options:

Train specific models:

bash
python scripts/train_all_models.py --models densenet alexnet
Change epochs:

bash
python scripts/train_all_models.py --epochs 50
Run in Google Colab
Open notebooks/ham10000-colab.ipynb in Colab

Upload kaggle.json when prompted

Run all cells to download, train, and evaluate the three models with plots and a comparison table

Models
Sequential CNN (Custom)
4 conv blocks → BN → MaxPool → Dropout

GlobalAveragePooling + Dense head

Strengths: small footprint, fast experimentation

AlexNet (Adapted)
Large initial kernels + deep FC layers

Local Response Normalization and Dropout

Strengths: strong baseline, heavier compute

DenseNet (Light)
Dense connectivity for feature reuse

Transition layers with compression

Strengths: parameter-efficient, strong accuracy

Data Pipeline
Resolve image paths across parts 1 and 2

Resize to 224×224 RGB, normalize to

Balancing via class resampling or class weights

Augmentations: rotation, shifts, shear, zoom, flips, brightness/channel jitter (train only)

Training
Optimizer: Adam (configurable), categorical cross-entropy

Callbacks: EarlyStopping, ReduceLROnPlateau, ModelCheckpoint, TensorBoard

Reproducible with fixed seeds

Outputs:

results/<Model>/best_model.h5

results/<Model>/training_curves.png

results/<Model>/*_confusion_matrix.png

results/final_model_comparison.csv

Evaluation
Metrics: accuracy, precision, recall, F1 (macro + per class)

Confusion matrix (normalized), ROC and PR curves per class

Classification reports saved to CSV

Sample prediction gallery with confidence

Expected Benchmarks
Note: Results vary with hardware and RNG; below are typical on balanced splits.

Sequential CNN: ~0.70–0.74 test accuracy

AlexNet: ~0.73–0.76 test accuracy

DenseNet Light: ~0.75–0.78 test accuracy

Configuration
Adjust src/utils/config.py for:

Image size, batch size, class list

Augmentation strengths

Training epochs, patience, learning rates

Model-specific hyperparameters

Usage Examples
Train all models:

bash
python scripts/train_all_models.py
Train DenseNet only for 30 epochs:

bash
python scripts/train_all_models.py --models densenet --epochs 30
Download only:

bash
python scripts/download_data.py
Ethics & Disclaimer
For research and educational use; not a medical device

Do not use for clinical decisions without proper validation, regulatory clearance, and oversight

Dataset is non-commercial; comply with HAM10000 license and citation requirements

License
Code: MIT License

Data: CC BY-NC 4.0 (HAM10000); not redistributed in this repository

Acknowledgements
HAM10000 authors and dataset providers

Keras/TensorFlow community for deep learning components

Contact
Author: Samad

GitHub: <your-username>

Issues: Please open a GitHub issue with logs, environment, and steps to reproduce
