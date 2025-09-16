# Create the main training script
train_all_models_py = '''#!/usr/bin/env python3
"""
Main script to train all skin cancer detection models on HAM10000 dataset.

This script:
1. Downloads and prepares the HAM10000 dataset
2. Trains three different models (Sequential CNN, AlexNet, DenseNet)
3. Evaluates all models and compares performance
4. Generates comprehensive reports and visualizations
"""
import os
import sys
import argparse
import warnings
from pathlib import Path

# Add src to path for imports
sys.path.insert(0, str(Path(__file__).parent.parent / 'src'))

import numpy as np
import tensorflow as tf
from tensorflow import keras

# Import custom modules
from src.utils import get_logger, DATASET_CONFIG, MODEL_CONFIGS, TRAINING_CONFIG, BASE_DIR
from src.data.download import prepare_dataset
from src.data.preprocessing import prepare_ham10000_data
from src.models.base_model import ModelBuilder
from src.training.trainer import MultiModelTrainer
from src.evaluation.metrics import ModelEvaluator

# Suppress warnings for cleaner output
warnings.filterwarnings('ignore', category=FutureWarning)
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'

logger = get_logger(__name__)

def setup_environment():
    """Set up the training environment."""
    # Set random seeds for reproducibility
    np.random.seed(42)
    tf.random.set_seed(42)
    
    # Configure GPU if available
    gpus = tf.config.experimental.list_physical_devices('GPU')
    if gpus:
        try:
            for gpu in gpus:
                tf.config.experimental.set_memory_growth(gpu, True)
            logger.info(f"Found {len(gpus)} GPU(s): {[gpu.name for gpu in gpus]}")
        except RuntimeError as e:
            logger.warning(f"GPU setup failed: {e}")
    else:
        logger.info("No GPU found, using CPU")
    
    # Create necessary directories
    for directory in [BASE_DIR / 'data', BASE_DIR / 'results', BASE_DIR / 'logs']:
        directory.mkdir(parents=True, exist_ok=True)

def download_and_prepare_data():
    """Download and prepare HAM10000 dataset."""
    logger.info("=" * 60)
    logger.info("STEP 1: Data Preparation")
    logger.info("=" * 60)
    
    try:
        # Download dataset
        df = prepare_dataset()
        logger.info(f"Dataset prepared successfully with {len(df)} samples")
        
        # Prepare data for training
        csv_path = BASE_DIR / 'data' / 'ham10000_prepared.csv'
        data_dict = prepare_ham10000_data(
            csv_path=str(csv_path),
            image_size=DATASET_CONFIG['image_size'],
            balance_method=DATASET_CONFIG['balance_method']
        )
        
        logger.info("Data preparation completed successfully")
        return data_dict
        
    except Exception as e:
        logger.error(f"Data preparation failed: {e}")
        raise

def create_models():
    """Create all model instances."""
    logger.info("=" * 60)
    logger.info("STEP 2: Model Creation")
    logger.info("=" * 60)
    
    models = {}
    
    for model_type, config in MODEL_CONFIGS.items():
        try:
            logger.info(f"Creating {config['name']} model...")
            
            model = ModelBuilder.create_model(
                model_type=model_type,
                input_shape=config['input_shape'],
                num_classes=DATASET_CONFIG['num_classes']
            )
            
            # Compile model
            model.compile_model(
                learning_rate=config['learning_rate'],
                optimizer='adam',
                loss='categorical_crossentropy',
                metrics=['accuracy']
            )
            
            models[model_type] = model
            param_count = model.count_parameters()
            logger.info(f"✓ {config['name']}: {param_count['total']:,} parameters")
            
        except Exception as e:
            logger.error(f"Failed to create {model_type}: {e}")
    
    logger.info(f"Created {len(models)} models successfully")
    return models

def train_models(models, data_dict):
    """Train all models."""
    logger.info("=" * 60)
    logger.info("STEP 3: Model Training")
    logger.info("=" * 60)
    
    # Create trainer
    trainer = MultiModelTrainer(save_dir=BASE_DIR / 'results')
    
    # Train all models
    training_results = trainer.train_models(
        models=models,
        train_data=data_dict['train_generator'],
        val_data=data_dict['val_generator'],
        epochs=TRAINING_CONFIG['epochs'],
        class_weights=data_dict['class_weights']
    )
    
    return training_results

def evaluate_models(models, data_dict, training_results):
    """Evaluate all trained models."""
    logger.info("=" * 60)
    logger.info("STEP 4: Model Evaluation")
    logger.info("=" * 60)
    
    evaluation_results = {}
    
    for model_name, model in models.items():
        if model_name not in training_results or 'error' in training_results[model_name]:
            logger.warning(f"Skipping evaluation for {model_name} (training failed)")
            continue
            
        try:
            logger.info(f"Evaluating {model_name}...")
            
            # Load best model
            trainer = training_results[model_name]['trainer']
            trainer.load_best_model()
            
            # Create evaluator
            evaluator = ModelEvaluator(
                model=model,
                class_names=DATASET_CONFIG['classes']
            )
            
            # Evaluate on test set
            results = evaluator.evaluate(
                X_test=data_dict['X_test'],
                y_test=data_dict['y_test'],
                save_dir=BASE_DIR / 'results' / model_name,
                plot_results=True
            )
            
            evaluation_results[model_name] = {
                'evaluator': evaluator,
                'results': results
            }
            
            # Print summary
            evaluator.print_summary()
            
        except Exception as e:
            logger.error(f"Evaluation failed for {model_name}: {e}")
    
    return evaluation_results

def generate_comparison_report(training_results, evaluation_results):
    """Generate final comparison report."""
    logger.info("=" * 60)
    logger.info("STEP 5: Generating Comparison Report")
    logger.info("=" * 60)
    
    comparison_data = []
    
    for model_name in training_results.keys():
        if 'error' in training_results[model_name]:
            continue
            
        train_result = training_results[model_name]
        eval_result = evaluation_results.get(model_name, {}).get('results', {})
        
        row = {
            'Model': model_name,
            'Training Time (s)': f"{train_result['training_time']:.1f}",
            'Parameters': f"{train_result['parameters']['total']:,}",
            'Accuracy': f"{eval_result.get('accuracy', 0):.4f}",
            'Precision': f"{eval_result.get('precision_macro', 0):.4f}",
            'Recall': f"{eval_result.get('recall_macro', 0):.4f}",
            'F1-Score': f"{eval_result.get('f1_macro', 0):.4f}"
        }
        comparison_data.append(row)
    
    # Create comparison DataFrame
    import pandas as pd
    comparison_df = pd.DataFrame(comparison_data)
    
    # Save to CSV
    comparison_path = BASE_DIR / 'results' / 'final_model_comparison.csv'
    comparison_df.to_csv(comparison_path, index=False)
    
    # Print comparison table
    logger.info("\\nFINAL MODEL COMPARISON:")
    logger.info("=" * 80)
    logger.info(comparison_df.to_string(index=False))
    logger.info("=" * 80)
    
    logger.info(f"\\nComparison report saved to: {comparison_path}")
    
    # Find best model
    if len(comparison_data) > 0:
        best_model = max(comparison_data, key=lambda x: float(x['Accuracy']))
        logger.info(f"\\n🏆 Best performing model: {best_model['Model']} "
                   f"(Accuracy: {best_model['Accuracy']})")

def main():
    """Main execution function."""
    parser = argparse.ArgumentParser(description='Train skin cancer detection models')
    parser.add_argument('--epochs', type=int, default=None, 
                       help='Number of epochs to train (default from config)')
    parser.add_argument('--batch-size', type=int, default=None,
                       help='Batch size (default from config)')
    parser.add_argument('--no-evaluation', action='store_true',
                       help='Skip model evaluation step')
    parser.add_argument('--models', nargs='+', 
                       choices=['sequential_cnn', 'alexnet', 'densenet'],
                       default=['sequential_cnn', 'alexnet', 'densenet'],
                       help='Models to train')
    
    args = parser.parse_args()
    
    logger.info("🚀 Starting Skin Cancer Detection Model Training Pipeline")
    logger.info(f"Target models: {args.models}")
    
    try:
        # Setup
        setup_environment()
        
        # Step 1: Data preparation
        data_dict = download_and_prepare_data()
        
        # Step 2: Model creation
        all_models = create_models()
        models = {k: v for k, v in all_models.items() if k in args.models}
        
        # Step 3: Training
        training_results = train_models(models, data_dict)
        
        # Step 4: Evaluation (optional)
        evaluation_results = {}
        if not args.no_evaluation:
            evaluation_results = evaluate_models(models, data_dict, training_results)
        
        # Step 5: Final report
        if evaluation_results:
            generate_comparison_report(training_results, evaluation_results)
        
        logger.info("\\n✅ Pipeline completed successfully!")
        logger.info(f"Results saved to: {BASE_DIR / 'results'}")
        
    except KeyboardInterrupt:
        logger.info("\\n⚠️  Training interrupted by user")
        sys.exit(1)
    except Exception as e:
        logger.error(f"\\n❌ Pipeline failed: {e}")
        sys.exit(1)

if __name__ == "__main__":
    main()
'''

print("Main training script (scripts/train_all_models.py):")
print(train_all_models_py[:3000] + "..." if len(train_all_models_py) > 3000 else train_all_models_py)
print("\n" + "="*50 + "\n")

# Create a simple download script
download_script_py = '''#!/usr/bin/env python3
"""
Standalone script to download HAM10000 dataset.
"""
import sys
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent / 'src'))

from src.data.download import prepare_dataset
from src.utils import get_logger

logger = get_logger(__name__)

def main():
    """Download HAM10000 dataset."""
    logger.info("Downloading HAM10000 dataset...")
    
    try:
        df = prepare_dataset()
        logger.info(f"Dataset downloaded successfully! {len(df)} samples prepared.")
        
    except Exception as e:
        logger.error(f"Download failed: {e}")
        logger.error("Please ensure:")
        logger.error("1. You have a Kaggle account and API key")
        logger.error("2. kaggle.json is placed in ~/.kaggle/")
        logger.error("3. Run: chmod 600 ~/.kaggle/kaggle.json")
        sys.exit(1)

if __name__ == "__main__":
    main()
'''

print("Download script (scripts/download_data.py):")
print(download_script_py)