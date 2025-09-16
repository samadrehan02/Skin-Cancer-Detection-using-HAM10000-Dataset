# Create configuration file
config_py = """\"\"\"
Configuration settings for the skin cancer detection project.
\"\"\"
import os
from pathlib import Path

# Base directories
BASE_DIR = Path(__file__).parent.parent.parent
DATA_DIR = BASE_DIR / "data"
RESULTS_DIR = BASE_DIR / "results"
MODELS_DIR = RESULTS_DIR / "models"
PLOTS_DIR = RESULTS_DIR / "plots"
METRICS_DIR = RESULTS_DIR / "metrics"

# Create directories if they don't exist
for directory in [DATA_DIR, RESULTS_DIR, MODELS_DIR, PLOTS_DIR, METRICS_DIR]:
    directory.mkdir(parents=True, exist_ok=True)

# Dataset configuration
DATASET_CONFIG = {
    'name': 'kmader/skin-cancer-mnist-ham10000',
    'image_size': (224, 224),  # Standard for most models
    'batch_size': 32,
    'validation_split': 0.2,
    'test_split': 0.1,
    'classes': ['akiec', 'bcc', 'bkl', 'df', 'mel', 'nv', 'vasc'],
    'num_classes': 7,
    'balance_dataset': True,
    'balance_method': 'oversample'  # 'oversample', 'undersample', 'class_weights'
}

# Model configurations
MODEL_CONFIGS = {
    'sequential_cnn': {
        'name': 'Sequential CNN',
        'input_shape': (224, 224, 3),
        'learning_rate': 0.001,
        'dropout_rate': 0.3,
        'batch_norm': True
    },
    'alexnet': {
        'name': 'AlexNet',
        'input_shape': (224, 224, 3),
        'learning_rate': 0.0001,
        'dropout_rate': 0.5,
        'local_response_norm': True
    },
    'densenet': {
        'name': 'DenseNet',
        'input_shape': (224, 224, 3),
        'learning_rate': 0.0001,
        'growth_rate': 32,
        'depth': 40,
        'compression': 0.5,
        'dropout_rate': 0.0
    }
}

# Training configuration
TRAINING_CONFIG = {
    'epochs': 50,
    'patience': 10,
    'min_delta': 0.001,
    'monitor': 'val_loss',
    'mode': 'min',
    'save_best_only': True,
    'reduce_lr_patience': 5,
    'reduce_lr_factor': 0.5,
    'min_lr': 1e-7,
    'early_stopping': True
}

# Data augmentation configuration
AUGMENTATION_CONFIG = {
    'rotation_range': 20,
    'width_shift_range': 0.2,
    'height_shift_range': 0.2,
    'shear_range': 0.2,
    'zoom_range': 0.2,
    'horizontal_flip': True,
    'vertical_flip': True,
    'fill_mode': 'nearest',
    'brightness_range': [0.8, 1.2],
    'channel_shift_range': 20.0
}

# Evaluation configuration
EVALUATION_CONFIG = {
    'metrics': ['accuracy', 'precision', 'recall', 'f1_score'],
    'confusion_matrix': True,
    'classification_report': True,
    'roc_curve': True,
    'precision_recall_curve': True
}

# Logging configuration
LOGGING_CONFIG = {
    'level': 'INFO',
    'format': '%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    'log_file': 'training.log'
}

# Random seed for reproducibility
RANDOM_SEED = 42
\"\"\"

print("Configuration file (src/utils/config.py):")
print(config_py)
print("\n" + "="*50 + "\n")

# Create logger utility
logger_py = """\"\"\"
Logging utility for the project.
\"\"\"
import logging
import sys
from pathlib import Path
from .config import LOGGING_CONFIG, BASE_DIR

def setup_logger(name: str, log_file: str = None, level: str = 'INFO') -> logging.Logger:
    \"\"\"
    Set up a logger with console and file handlers.
    
    Args:
        name: Logger name
        log_file: Log file path (optional)
        level: Logging level
        
    Returns:
        Configured logger
    \"\"\"
    logger = logging.getLogger(name)
    logger.setLevel(getattr(logging, level.upper()))
    
    # Clear existing handlers
    logger.handlers = []
    
    # Console handler
    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setLevel(getattr(logging, level.upper()))
    console_formatter = logging.Formatter(LOGGING_CONFIG['format'])
    console_handler.setFormatter(console_formatter)
    logger.addHandler(console_handler)
    
    # File handler (optional)
    if log_file:
        log_path = BASE_DIR / 'logs'
        log_path.mkdir(parents=True, exist_ok=True)
        file_handler = logging.FileHandler(log_path / log_file)
        file_handler.setLevel(getattr(logging, level.upper()))
        file_formatter = logging.Formatter(LOGGING_CONFIG['format'])
        file_handler.setFormatter(file_formatter)
        logger.addHandler(file_handler)
    
    return logger

def get_logger(name: str) -> logging.Logger:
    \"\"\"Get or create a logger with default settings.\"\"\"
    return setup_logger(name, LOGGING_CONFIG['log_file'], LOGGING_CONFIG['level'])
\"\"\"

print("Logger utility (src/utils/logger.py):")
print(logger_py)