# Create training module
trainer_py = '''"""
Training module for skin cancer detection models.
"""
import os
import time
import numpy as np
import pandas as pd
from pathlib import Path
from typing import Dict, Any, Optional, Tuple, List
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras.callbacks import (
    EarlyStopping, ReduceLROnPlateau, ModelCheckpoint, TensorBoard, CSVLogger
)
from ..utils import get_logger, TRAINING_CONFIG, MODELS_DIR, RANDOM_SEED
from ..models.base_model import BaseModel
from .callbacks import CustomCallbacks

logger = get_logger(__name__)

class ModelTrainer:
    """Trainer class for skin cancer detection models."""
    
    def __init__(
        self,
        model: BaseModel,
        model_name: str = None,
        save_dir: Path = None
    ):
        """
        Initialize the trainer.
        
        Args:
            model: Model to train
            model_name: Name for saving (default: model's name)
            save_dir: Directory to save results (default: MODELS_DIR)
        """
        self.model = model
        self.model_name = model_name or model.model_name
        self.save_dir = save_dir or (MODELS_DIR / self.model_name)
        self.save_dir.mkdir(parents=True, exist_ok=True)
        
        self.history = None
        self.training_time = 0
        
        # Set random seeds
        tf.random.set_seed(RANDOM_SEED)
        np.random.seed(RANDOM_SEED)
        
    def create_callbacks(
        self,
        monitor: str = 'val_loss',
        patience: int = 10,
        min_delta: float = 0.001,
        reduce_lr_patience: int = 5
    ) -> List[keras.callbacks.Callback]:
        """
        Create training callbacks.
        
        Args:
            monitor: Metric to monitor
            patience: Early stopping patience
            min_delta: Minimum change threshold
            reduce_lr_patience: Patience for learning rate reduction
            
        Returns:
            List of callbacks
        """
        callbacks = []
        
        # Model checkpointing
        checkpoint_path = self.save_dir / 'best_model.h5'
        checkpoint = ModelCheckpoint(
            filepath=str(checkpoint_path),
            monitor=monitor,
            save_best_only=True,
            save_weights_only=False,
            mode='min' if 'loss' in monitor else 'max',
            verbose=1
        )
        callbacks.append(checkpoint)
        
        # Early stopping
        if TRAINING_CONFIG['early_stopping']:
            early_stop = EarlyStopping(
                monitor=monitor,
                patience=patience,
                min_delta=min_delta,
                mode='min' if 'loss' in monitor else 'max',
                restore_best_weights=True,
                verbose=1
            )
            callbacks.append(early_stop)
        
        # Learning rate reduction
        reduce_lr = ReduceLROnPlateau(
            monitor=monitor,
            factor=TRAINING_CONFIG['reduce_lr_factor'],
            patience=reduce_lr_patience,
            min_lr=TRAINING_CONFIG['min_lr'],
            mode='min' if 'loss' in monitor else 'max',
            verbose=1
        )
        callbacks.append(reduce_lr)
        
        # TensorBoard logging
        tensorboard_dir = self.save_dir / 'tensorboard'
        tensorboard = TensorBoard(
            log_dir=str(tensorboard_dir),
            histogram_freq=1,
            write_graph=True,
            write_images=True,
            update_freq='epoch'
        )
        callbacks.append(tensorboard)
        
        # CSV logging
        csv_logger = CSVLogger(
            filename=str(self.save_dir / 'training_log.csv'),
            append=True
        )
        callbacks.append(csv_logger)
        
        # Custom callbacks
        custom_callbacks = CustomCallbacks(self.save_dir)
        callbacks.append(custom_callbacks)
        
        return callbacks
    
    def train(
        self,
        train_data: tf.keras.utils.Sequence,
        val_data: tf.keras.utils.Sequence,
        epochs: int = None,
        class_weights: Dict[int, float] = None,
        **kwargs
    ) -> keras.callbacks.History:
        """
        Train the model.
        
        Args:
            train_data: Training data generator
            val_data: Validation data generator
            epochs: Number of epochs (default from config)
            class_weights: Class weights for imbalanced data
            **kwargs: Additional arguments for model.fit
            
        Returns:
            Training history
        """
        if not self.model.is_compiled:
            raise ValueError("Model must be compiled before training")
        
        epochs = epochs or TRAINING_CONFIG['epochs']
        
        logger.info(f"Starting training for {self.model_name}")
        logger.info(f"Training for {epochs} epochs")
        logger.info(f"Model parameters: {self.model.count_parameters()}")
        
        # Create callbacks
        callbacks = self.create_callbacks(
            monitor=TRAINING_CONFIG['monitor'],
            patience=TRAINING_CONFIG['patience'],
            min_delta=TRAINING_CONFIG['min_delta'],
            reduce_lr_patience=TRAINING_CONFIG['reduce_lr_patience']
        )
        
        # Start training
        start_time = time.time()
        
        try:
            self.history = self.model.model.fit(
                train_data,
                epochs=epochs,
                validation_data=val_data,
                callbacks=callbacks,
                class_weight=class_weights,
                verbose=1,
                **kwargs
            )
            
            self.training_time = time.time() - start_time
            
            logger.info(f"Training completed in {self.training_time:.2f} seconds")
            logger.info(f"Best validation loss: {min(self.history.history['val_loss']):.4f}")
            
            # Save training summary
            self.save_training_summary()
            
            return self.history
            
        except Exception as e:
            logger.error(f"Training failed: {e}")
            raise
    
    def save_training_summary(self):
        """Save training summary to file."""
        if self.history is None:
            return
            
        summary = {
            'model_name': self.model_name,
            'training_time': self.training_time,
            'epochs_trained': len(self.history.history['loss']),
            'best_val_loss': min(self.history.history['val_loss']),
            'best_val_accuracy': max(self.history.history.get('val_accuracy', [0])),
            'final_lr': self.history.history.get('lr', [0])[-1] if 'lr' in self.history.history else 'N/A',
            'parameters': self.model.count_parameters()
        }
        
        summary_df = pd.DataFrame([summary])
        summary_path = self.save_dir / 'training_summary.csv'
        summary_df.to_csv(summary_path, index=False)
        
        logger.info(f"Training summary saved to {summary_path}")
    
    def save_model(self, filename: str = None):
        """Save the trained model."""
        if filename is None:
            filename = f"{self.model_name}_final.h5"
            
        model_path = self.save_dir / filename
        self.model.save_model(str(model_path))
        
    def load_best_model(self):
        """Load the best model from training."""
        best_model_path = self.save_dir / 'best_model.h5'
        if best_model_path.exists():
            self.model.load_model(str(best_model_path))
            logger.info("Best model loaded successfully")
        else:
            logger.warning("Best model file not found")

class MultiModelTrainer:
    """Trainer for comparing multiple models."""
    
    def __init__(self, save_dir: Path = None):
        """Initialize multi-model trainer."""
        self.save_dir = save_dir or MODELS_DIR
        self.results = {}
        
    def train_models(
        self,
        models: Dict[str, BaseModel],
        train_data: tf.keras.utils.Sequence,
        val_data: tf.keras.utils.Sequence,
        epochs: int = None,
        class_weights: Dict[int, float] = None
    ) -> Dict[str, Any]:
        """
        Train multiple models and compare results.
        
        Args:
            models: Dictionary of models to train
            train_data: Training data generator
            val_data: Validation data generator
            epochs: Number of epochs
            class_weights: Class weights
            
        Returns:
            Dictionary of training results
        """
        results = {}
        
        for model_name, model in models.items():
            logger.info(f"\\n{'='*50}")
            logger.info(f"Training {model_name}")
            logger.info(f"{'='*50}")
            
            try:
                trainer = ModelTrainer(
                    model=model,
                    model_name=model_name,
                    save_dir=self.save_dir / model_name
                )
                
                history = trainer.train(
                    train_data=train_data,
                    val_data=val_data,
                    epochs=epochs,
                    class_weights=class_weights
                )
                
                results[model_name] = {
                    'trainer': trainer,
                    'history': history,
                    'training_time': trainer.training_time,
                    'parameters': model.count_parameters()
                }
                
                logger.info(f"{model_name} training completed successfully")
                
            except Exception as e:
                logger.error(f"Failed to train {model_name}: {e}")
                results[model_name] = {'error': str(e)}
        
        self.results = results
        self.save_comparison_results()
        
        return results
    
    def save_comparison_results(self):
        """Save comparison results to CSV."""
        if not self.results:
            return
            
        comparison_data = []
        
        for model_name, result in self.results.items():
            if 'error' in result:
                continue
                
            history = result['history']
            row = {
                'model_name': model_name,
                'training_time': result['training_time'],
                'epochs_trained': len(history.history['loss']),
                'best_val_loss': min(history.history['val_loss']),
                'best_val_accuracy': max(history.history.get('val_accuracy', [0])),
                'final_train_loss': history.history['loss'][-1],
                'final_train_accuracy': history.history.get('accuracy', [0])[-1],
                'total_parameters': result['parameters']['total'],
                'trainable_parameters': result['parameters']['trainable']
            }
            comparison_data.append(row)
        
        if comparison_data:
            comparison_df = pd.DataFrame(comparison_data)
            comparison_path = self.save_dir / 'model_comparison.csv'
            comparison_df.to_csv(comparison_path, index=False)
            
            logger.info(f"Model comparison results saved to {comparison_path}")
            logger.info("\\nModel Comparison Summary:")
            logger.info(comparison_df.to_string(index=False))
'''

print("Training module (src/training/trainer.py):")
print(trainer_py[:2500] + "..." if len(trainer_py) > 2500 else trainer_py)
print("\n" + "="*50 + "\n")