# Skin Cancer Detection Repository - Complete File Structure

## Quick Start Guide

### 1. **Clone and Setup**
```bash
git clone https://github.com/your-username/skin-cancer-detection-ham10000.git
cd skin-cancer-detection-ham10000
pip install -r requirements.txt
```

### 2. **Setup Kaggle API**
```bash
# Download kaggle.json from your Kaggle account
mkdir ~/.kaggle
cp kaggle.json ~/.kaggle/
chmod 600 ~/.kaggle/kaggle.json
```

### 3. **Run Complete Pipeline**
```bash
# Train all models (Sequential CNN, AlexNet, DenseNet)
python scripts/train_all_models.py

# Or train specific models only
python scripts/train_all_models.py --models sequential_cnn densenet
```

### 4. **Use Colab Notebook** 
Upload `notebooks/ham10000-complete-pipeline.ipynb` to Google Colab for interactive training.

---

## Complete Repository Structure

```
skin-cancer-detection-ham10000/
│
├── README.md                          # Main project documentation
├── LICENSE                            # MIT License
├── requirements.txt                   # Python dependencies
├── setup.py                          # Package installation
├── .gitignore                        # Git ignore rules
│
├── data/                             # Data directory (created at runtime)
│   ├── README.md                     # Data usage instructions
│   └── [Downloaded HAM10000 files]   # Dataset files (not in repo)
│
├── notebooks/                        # Jupyter notebooks
│   ├── ham10000-complete-pipeline.ipynb  # Complete Colab notebook
│   ├── 01_data_exploration.ipynb     # Data exploration
│   ├── 02_model_training.ipynb       # Model training
│   └── 03_results_analysis.ipynb     # Results analysis
│
├── src/                              # Source code
│   ├── __init__.py
│   │
│   ├── utils/                        # Utility modules
│   │   ├── __init__.py
│   │   ├── config.py                 # Configuration settings
│   │   └── logger.py                 # Logging utilities
│   │
│   ├── data/                         # Data handling
│   │   ├── __init__.py
│   │   ├── download.py               # Dataset download
│   │   ├── preprocessing.py          # Data preprocessing
│   │   └── augmentation.py           # Data augmentation
│   │
│   ├── models/                       # Model architectures
│   │   ├── __init__.py
│   │   ├── base_model.py             # Base model class
│   │   ├── sequential_cnn.py         # Sequential CNN
│   │   ├── alexnet.py                # AlexNet implementation
│   │   └── densenet.py               # DenseNet implementation
│   │
│   ├── training/                     # Training pipeline
│   │   ├── __init__.py
│   │   ├── trainer.py                # Training orchestrator
│   │   └── callbacks.py              # Custom callbacks
│   │
│   └── evaluation/                   # Evaluation metrics
│       ├── __init__.py
│       ├── metrics.py                # Performance evaluation
│       └── visualization.py          # Result visualization
│
├── scripts/                          # Executable scripts
│   ├── download_data.py              # Download HAM10000
│   ├── train_all_models.py           # Train all models
│   ├── train_single_model.py         # Train single model
│   └── compare_models.py             # Model comparison
│
├── tests/                            # Unit tests
│   ├── __init__.py
│   ├── test_data_preprocessing.py    # Data tests
│   ├── test_models.py                # Model tests
│   ├── test_training.py              # Training tests
│   └── test_evaluation.py            # Evaluation tests
│
├── results/                          # Training outputs
│   ├── models/                       # Saved models
│   │   ├── Sequential_CNN/
│   │   ├── AlexNet/
│   │   └── DenseNet/
│   ├── plots/                        # Generated plots
│   └── metrics/                      # Performance metrics
│
├── docs/                             # Documentation
│   ├── MODEL_ARCHITECTURES.md        # Model descriptions
│   ├── TRAINING_GUIDE.md             # Training instructions
│   ├── EVALUATION_GUIDE.md           # Evaluation methods
│   └── API_REFERENCE.md              # Code documentation
│
└── .github/                          # GitHub workflows
    └── workflows/
        ├── ci.yaml                   # Continuous integration
        └── tests.yaml                # Automated testing
```

---

## Key Files Detailed

### Core Implementation Files

#### `src/utils/config.py` - Configuration Hub
```python
# Dataset configuration
DATASET_CONFIG = {
    'name': 'kmader/skin-cancer-mnist-ham10000',
    'image_size': (224, 224),
    'batch_size': 32,
    'classes': ['akiec', 'bcc', 'bkl', 'df', 'mel', 'nv', 'vasc'],
    'num_classes': 7,
    'balance_dataset': True
}

# Model configurations for all three architectures
MODEL_CONFIGS = {
    'sequential_cnn': {...},
    'alexnet': {...},
    'densenet': {...}
}
```

#### `src/models/base_model.py` - Model Foundation
- Abstract base class for all models
- Common methods: compile, save, load, parameter counting
- Model factory for creating different architectures

#### `src/training/trainer.py` - Training Pipeline
- `ModelTrainer` class for single model training
- `MultiModelTrainer` class for comparing multiple models
- Automated callbacks, checkpointing, and logging

#### `src/evaluation/metrics.py` - Comprehensive Evaluation
- Accuracy, precision, recall, F1-score calculations
- Confusion matrix and classification report generation
- ROC curves and precision-recall curves
- Visualization and result saving

### Executable Scripts

#### `scripts/train_all_models.py` - Main Training Script
```bash
# Train all models with default settings
python scripts/train_all_models.py

# Customize training
python scripts/train_all_models.py --epochs 50 --models densenet alexnet
```

#### `scripts/download_data.py` - Dataset Download
```bash
# Download HAM10000 dataset
python scripts/download_data.py
```

### Notebooks

#### `notebooks/ham10000-complete-pipeline.ipynb` - Complete Pipeline
- Interactive Jupyter/Colab notebook
- Step-by-step implementation with explanations
- Data exploration and visualization
- Model training and comparison
- Results analysis and interpretation

---

## Model Architectures Implemented

### 1. Sequential CNN
- **Architecture**: Progressive feature extraction with 4 convolutional blocks
- **Features**: Batch normalization, dropout, global average pooling
- **Parameters**: ~777K parameters
- **Best for**: Balanced accuracy and training speed

### 2. AlexNet (Adapted)
- **Architecture**: Classic CNN with large kernels and dense layers
- **Features**: Local response normalization, heavy dropout
- **Parameters**: ~60M parameters
- **Best for**: Complex feature learning, requires more data

### 3. DenseNet (Lightweight)
- **Architecture**: Dense connections between layers for feature reuse
- **Features**: Growth rate control, compression layers
- **Parameters**: ~1.2M parameters
- **Best for**: Efficient training with good performance

---

## Usage Examples

### Python API Usage
```python
from src.models.base_model import ModelBuilder
from src.training.trainer import ModelTrainer
from src.evaluation.metrics import ModelEvaluator

# Create model
model = ModelBuilder.create_model('densenet', input_shape=(224, 224, 3))
model.compile_model(learning_rate=0.001)

# Train model
trainer = ModelTrainer(model)
history = trainer.train(train_data, val_data, epochs=25)

# Evaluate model
evaluator = ModelEvaluator(model)
results = evaluator.evaluate(X_test, y_test)
```

### Command Line Usage
```bash
# Download data
python scripts/download_data.py

# Train specific model
python -m src.training.train --model densenet --epochs 30

# Compare all models
python scripts/train_all_models.py --epochs 25

# Evaluate saved model
python -m src.evaluation.evaluate --model-path results/models/DenseNet/best.h5
```

---

## Expected Results

### Performance Benchmarks
Based on HAM10000 dataset (balanced):

| Model | Accuracy | Precision | Recall | F1-Score | Parameters | Training Time |
|-------|----------|-----------|--------|----------|------------|---------------|
| Sequential CNN | ~0.72 | ~0.71 | ~0.70 | ~0.70 | 777K | ~15 min |
| AlexNet | ~0.75 | ~0.74 | ~0.73 | ~0.73 | 60M | ~25 min |
| DenseNet | ~0.77 | ~0.76 | ~0.75 | ~0.75 | 1.2M | ~20 min |

*Results may vary based on hardware and random initialization*

---

## Customization Guide

### Adding New Models
1. Create new model class inheriting from `BaseModel`
2. Implement `build_model()` method
3. Add to `ModelBuilder.create_model()` factory
4. Update `MODEL_CONFIGS` in config.py

### Modifying Training
- Adjust hyperparameters in `src/utils/config.py`
- Add custom callbacks in `src/training/callbacks.py`  
- Modify data augmentation in `src/data/preprocessing.py`

### Custom Evaluation
- Add new metrics to `src/evaluation/metrics.py`
- Create custom visualization functions
- Extend evaluation reports

---

## Troubleshooting

### Common Issues

1. **Kaggle API Setup**
   ```bash
   # Fix permissions
   chmod 600 ~/.kaggle/kaggle.json
   ```

2. **Memory Issues**
   ```python
   # Reduce batch size in config.py
   DATASET_CONFIG['batch_size'] = 16
   ```

3. **GPU Memory**
   ```python
   # Enable memory growth
   gpus = tf.config.experimental.list_physical_devices('GPU')
   for gpu in gpus:
       tf.config.experimental.set_memory_growth(gpu, True)
   ```

4. **Module Import Issues**
   ```bash
   # Install in development mode
   pip install -e .
   ```

---

## Contributing

### Development Setup
```bash
# Clone repository
git clone https://github.com/your-username/skin-cancer-detection-ham10000.git
cd skin-cancer-detection-ham10000

# Create virtual environment
python -m venv venv
source venv/bin/activate  # Linux/Mac
# venv\Scripts\activate    # Windows

# Install dependencies
pip install -r requirements.txt
pip install -r requirements-dev.txt

# Install in development mode
pip install -e .

# Run tests
pytest tests/
```

### Code Style
- Follow PEP 8 guidelines
- Use type hints where possible
- Add docstrings to all functions
- Format code with `black`
- Check with `flake8`

---

## License and Citation

### Repository License
MIT License - See LICENSE file for details

### Dataset License
HAM10000 dataset is under CC BY-NC 4.0 license. Please cite:

```bibtex
@article{tschandl2018ham10000,
  title={The HAM10000 dataset, a large collection of multi-source dermatoscopic images of common pigmented skin lesions},
  author={Tschandl, Philipp and Rosendahl, Cliff and Kittler, Harald},
  journal={Scientific data},
  volume={5},
  pages={180161},
  year={2018},
  publisher={Nature Publishing Group}
}
```

---

## Support

For issues and questions:
1. Check the troubleshooting section
2. Review existing GitHub issues
3. Create a new issue with detailed description
4. Include error logs and system information

**Happy coding! 🚀**