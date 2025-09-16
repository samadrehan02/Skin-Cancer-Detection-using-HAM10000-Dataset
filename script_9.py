# Create custom callbacks
callbacks_py = '''"""
Custom callbacks for training monitoring.
"""
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from tensorflow import keras
import tensorflow as tf
from ..utils import get_logger

logger = get_logger(__name__)

class CustomCallbacks(keras.callbacks.Callback):
    """Custom callback for additional monitoring and visualization."""
    
    def __init__(self, save_dir: Path):
        """Initialize custom callbacks."""
        super().__init__()
        self.save_dir = save_dir
        self.save_dir.mkdir(parents=True, exist_ok=True)
        
    def on_train_begin(self, logs=None):
        """Called at the beginning of training."""
        logger.info("Training started")
        self.train_losses = []
        self.val_losses = []
        self.train_accs = []
        self.val_accs = []
        
    def on_epoch_end(self, epoch, logs=None):
        """Called at the end of each epoch."""
        logs = logs or {}
        
        # Store metrics
        self.train_losses.append(logs.get('loss', 0))
        self.val_losses.append(logs.get('val_loss', 0))
        self.train_accs.append(logs.get('accuracy', 0))
        self.val_accs.append(logs.get('val_accuracy', 0))
        
        # Log progress every 5 epochs
        if (epoch + 1) % 5 == 0:
            logger.info(f"Epoch {epoch + 1}: loss={logs.get('loss', 0):.4f}, "
                       f"val_loss={logs.get('val_loss', 0):.4f}, "
                       f"accuracy={logs.get('accuracy', 0):.4f}, "
                       f"val_accuracy={logs.get('val_accuracy', 0):.4f}")
    
    def on_train_end(self, logs=None):
        """Called at the end of training."""
        logger.info("Training completed")
        self.plot_training_curves()
        
    def plot_training_curves(self):
        """Plot and save training curves."""
        try:
            fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))
            
            # Plot loss
            epochs = range(1, len(self.train_losses) + 1)
            ax1.plot(epochs, self.train_losses, 'bo-', label='Training Loss', alpha=0.8)
            ax1.plot(epochs, self.val_losses, 'ro-', label='Validation Loss', alpha=0.8)
            ax1.set_title('Training and Validation Loss')
            ax1.set_xlabel('Epochs')
            ax1.set_ylabel('Loss')
            ax1.legend()
            ax1.grid(True, alpha=0.3)
            
            # Plot accuracy
            ax2.plot(epochs, self.train_accs, 'bo-', label='Training Accuracy', alpha=0.8)
            ax2.plot(epochs, self.val_accs, 'ro-', label='Validation Accuracy', alpha=0.8)
            ax2.set_title('Training and Validation Accuracy')
            ax2.set_xlabel('Epochs')
            ax2.set_ylabel('Accuracy')
            ax2.legend()
            ax2.grid(True, alpha=0.3)
            
            plt.tight_layout()
            plt.savefig(self.save_dir / 'training_curves.png', dpi=300, bbox_inches='tight')
            plt.close()
            
            logger.info(f"Training curves saved to {self.save_dir / 'training_curves.png'}")
            
        except Exception as e:
            logger.warning(f"Failed to plot training curves: {e}")

class MemoryCallback(keras.callbacks.Callback):
    """Callback to monitor GPU memory usage."""
    
    def __init__(self):
        super().__init__()
        self.memory_usage = []
        
    def on_epoch_end(self, epoch, logs=None):
        """Monitor memory at end of each epoch."""
        try:
            # Get GPU memory info if available
            if tf.config.list_physical_devices('GPU'):
                memory_info = tf.config.experimental.get_memory_info('GPU:0')
                current_usage = memory_info['current'] / (1024**3)  # Convert to GB
                self.memory_usage.append(current_usage)
                
                if (epoch + 1) % 10 == 0:
                    logger.info(f"Epoch {epoch + 1}: GPU Memory Usage: {current_usage:.2f} GB")
                    
        except Exception as e:
            logger.warning(f"Could not monitor memory usage: {e}")

class LearningRateLogger(keras.callbacks.Callback):
    """Callback to log learning rate changes."""
    
    def on_epoch_end(self, epoch, logs=None):
        """Log current learning rate."""
        lr = float(keras.backend.get_value(self.model.optimizer.learning_rate))
        logs = logs or {}
        logs['lr'] = lr
        
        if (epoch + 1) % 10 == 0:
            logger.info(f"Epoch {epoch + 1}: Learning Rate: {lr:.2e}")
'''

print("Custom callbacks (src/training/callbacks.py):")
print(callbacks_py)
print("\n" + "="*50 + "\n")

# Create evaluation module
evaluation_py = '''"""
Evaluation module for model performance assessment.
"""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from typing import Dict, List, Tuple, Any
from sklearn.metrics import (
    confusion_matrix, classification_report, 
    accuracy_score, precision_recall_fscore_support,
    roc_curve, auc, precision_recall_curve
)
from sklearn.preprocessing import label_binarize
import tensorflow as tf
from ..utils import get_logger, DATASET_CONFIG, PLOTS_DIR
from ..models.base_model import BaseModel

logger = get_logger(__name__)

class ModelEvaluator:
    """Evaluator for skin cancer detection models."""
    
    def __init__(self, model: BaseModel, class_names: List[str] = None):
        """
        Initialize evaluator.
        
        Args:
            model: Trained model to evaluate
            class_names: Names of classes
        """
        self.model = model
        self.class_names = class_names or DATASET_CONFIG['classes']
        self.results = {}
        
    def evaluate(
        self,
        X_test: np.ndarray,
        y_test: np.ndarray,
        save_dir: Path = None,
        plot_results: bool = True
    ) -> Dict[str, Any]:
        """
        Comprehensive model evaluation.
        
        Args:
            X_test: Test images
            y_test: Test labels (one-hot encoded)
            save_dir: Directory to save results
            plot_results: Whether to generate plots
            
        Returns:
            Dictionary containing evaluation results
        """
        logger.info("Starting model evaluation...")
        
        save_dir = save_dir or PLOTS_DIR
        save_dir.mkdir(parents=True, exist_ok=True)
        
        # Make predictions
        y_pred_proba = self.model.model.predict(X_test)
        y_pred = np.argmax(y_pred_proba, axis=1)
        y_true = np.argmax(y_test, axis=1)
        
        # Basic metrics
        accuracy = accuracy_score(y_true, y_pred)
        precision, recall, f1, support = precision_recall_fscore_support(
            y_true, y_pred, average=None
        )
        
        # Overall metrics
        precision_macro = np.mean(precision)
        recall_macro = np.mean(recall)
        f1_macro = np.mean(f1)
        
        # Confusion matrix
        cm = confusion_matrix(y_true, y_pred)
        
        # Classification report
        report = classification_report(
            y_true, y_pred, 
            target_names=self.class_names,
            output_dict=True
        )
        
        # Store results
        self.results = {
            'accuracy': accuracy,
            'precision_per_class': precision,
            'recall_per_class': recall,
            'f1_per_class': f1,
            'support_per_class': support,
            'precision_macro': precision_macro,
            'recall_macro': recall_macro,
            'f1_macro': f1_macro,
            'confusion_matrix': cm,
            'classification_report': report,
            'y_true': y_true,
            'y_pred': y_pred,
            'y_pred_proba': y_pred_proba
        }
        
        # Generate plots
        if plot_results:
            self.plot_confusion_matrix(save_dir)
            self.plot_classification_report(save_dir)
            self.plot_roc_curves(save_dir)
            self.plot_precision_recall_curves(save_dir)
            self.plot_prediction_distribution(save_dir)
        
        # Save numerical results
        self.save_results(save_dir)
        
        logger.info(f"Evaluation completed. Accuracy: {accuracy:.4f}")
        
        return self.results
    
    def plot_confusion_matrix(self, save_dir: Path):
        """Plot and save confusion matrix."""
        plt.figure(figsize=(10, 8))
        
        cm = self.results['confusion_matrix']
        cm_normalized = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]
        
        sns.heatmap(
            cm_normalized,
            annot=True,
            fmt='.2f',
            cmap='Blues',
            xticklabels=self.class_names,
            yticklabels=self.class_names,
            cbar_kws={'label': 'Normalized Frequency'}
        )
        
        plt.title(f'{self.model.model_name} - Confusion Matrix')
        plt.xlabel('Predicted Label')
        plt.ylabel('True Label')
        plt.tight_layout()
        
        plt.savefig(save_dir / f'{self.model.model_name}_confusion_matrix.png', 
                   dpi=300, bbox_inches='tight')
        plt.close()
        
        logger.info(f"Confusion matrix saved to {save_dir}")
    
    def plot_classification_report(self, save_dir: Path):
        """Plot classification report as heatmap."""
        report_dict = self.results['classification_report']
        
        # Extract metrics for each class
        metrics_data = []
        for class_name in self.class_names:
            if class_name in report_dict:
                metrics_data.append([
                    report_dict[class_name]['precision'],
                    report_dict[class_name]['recall'],
                    report_dict[class_name]['f1-score']
                ])
        
        metrics_df = pd.DataFrame(
            metrics_data,
            columns=['Precision', 'Recall', 'F1-Score'],
            index=self.class_names
        )
        
        plt.figure(figsize=(8, 6))
        sns.heatmap(
            metrics_df,
            annot=True,
            fmt='.3f',
            cmap='RdYlBu_r',
            center=0.5,
            vmin=0,
            vmax=1
        )
        
        plt.title(f'{self.model.model_name} - Classification Metrics')
        plt.tight_layout()
        
        plt.savefig(save_dir / f'{self.model.model_name}_classification_report.png',
                   dpi=300, bbox_inches='tight')
        plt.close()
        
    def plot_roc_curves(self, save_dir: Path):
        """Plot ROC curves for each class."""
        y_test_bin = label_binarize(self.results['y_true'], classes=range(len(self.class_names)))
        y_pred_proba = self.results['y_pred_proba']
        
        plt.figure(figsize=(12, 8))
        
        colors = plt.cm.Set3(np.linspace(0, 1, len(self.class_names)))
        
        for i, (class_name, color) in enumerate(zip(self.class_names, colors)):
            fpr, tpr, _ = roc_curve(y_test_bin[:, i], y_pred_proba[:, i])
            roc_auc = auc(fpr, tpr)
            
            plt.plot(
                fpr, tpr, color=color, lw=2,
                label=f'{class_name} (AUC = {roc_auc:.2f})'
            )
        
        plt.plot([0, 1], [0, 1], 'k--', lw=2, label='Random Classifier')
        plt.xlim([0.0, 1.0])
        plt.ylim([0.0, 1.05])
        plt.xlabel('False Positive Rate')
        plt.ylabel('True Positive Rate')
        plt.title(f'{self.model.model_name} - ROC Curves')
        plt.legend(loc="lower right")
        plt.grid(True, alpha=0.3)
        
        plt.savefig(save_dir / f'{self.model.model_name}_roc_curves.png',
                   dpi=300, bbox_inches='tight')
        plt.close()
        
    def plot_precision_recall_curves(self, save_dir: Path):
        """Plot precision-recall curves for each class."""
        y_test_bin = label_binarize(self.results['y_true'], classes=range(len(self.class_names)))
        y_pred_proba = self.results['y_pred_proba']
        
        plt.figure(figsize=(12, 8))
        
        colors = plt.cm.Set3(np.linspace(0, 1, len(self.class_names)))
        
        for i, (class_name, color) in enumerate(zip(self.class_names, colors)):
            precision, recall, _ = precision_recall_curve(y_test_bin[:, i], y_pred_proba[:, i])
            avg_precision = auc(recall, precision)
            
            plt.plot(
                recall, precision, color=color, lw=2,
                label=f'{class_name} (AP = {avg_precision:.2f})'
            )
        
        plt.xlim([0.0, 1.0])
        plt.ylim([0.0, 1.05])
        plt.xlabel('Recall')
        plt.ylabel('Precision')
        plt.title(f'{self.model.model_name} - Precision-Recall Curves')
        plt.legend(loc="lower left")
        plt.grid(True, alpha=0.3)
        
        plt.savefig(save_dir / f'{self.model.model_name}_precision_recall_curves.png',
                   dpi=300, bbox_inches='tight')
        plt.close()
        
    def plot_prediction_distribution(self, save_dir: Path):
        """Plot prediction confidence distribution."""
        y_pred_proba = self.results['y_pred_proba']
        max_proba = np.max(y_pred_proba, axis=1)
        
        plt.figure(figsize=(10, 6))
        
        plt.hist(max_proba, bins=50, alpha=0.7, edgecolor='black')
        plt.xlabel('Maximum Prediction Confidence')
        plt.ylabel('Number of Samples')
        plt.title(f'{self.model.model_name} - Prediction Confidence Distribution')
        plt.axvline(np.mean(max_proba), color='red', linestyle='--', 
                   label=f'Mean Confidence: {np.mean(max_proba):.3f}')
        plt.legend()
        plt.grid(True, alpha=0.3)
        
        plt.savefig(save_dir / f'{self.model.model_name}_confidence_distribution.png',
                   dpi=300, bbox_inches='tight')
        plt.close()
        
    def save_results(self, save_dir: Path):
        """Save evaluation results to files."""
        # Save metrics summary
        summary = {
            'model_name': self.model.model_name,
            'accuracy': self.results['accuracy'],
            'precision_macro': self.results['precision_macro'],
            'recall_macro': self.results['recall_macro'],
            'f1_macro': self.results['f1_macro']
        }
        
        # Add per-class metrics
        for i, class_name in enumerate(self.class_names):
            summary[f'{class_name}_precision'] = self.results['precision_per_class'][i]
            summary[f'{class_name}_recall'] = self.results['recall_per_class'][i]
            summary[f'{class_name}_f1'] = self.results['f1_per_class'][i]
            summary[f'{class_name}_support'] = self.results['support_per_class'][i]
        
        # Save to CSV
        summary_df = pd.DataFrame([summary])
        summary_path = save_dir / f'{self.model.model_name}_evaluation_results.csv'
        summary_df.to_csv(summary_path, index=False)
        
        # Save detailed classification report
        report_df = pd.DataFrame(self.results['classification_report']).transpose()
        report_path = save_dir / f'{self.model.model_name}_classification_report.csv'
        report_df.to_csv(report_path)
        
        logger.info(f"Evaluation results saved to {save_dir}")
        
    def print_summary(self):
        """Print evaluation summary."""
        if not self.results:
            logger.warning("No evaluation results available")
            return
            
        print(f"\\n{'='*60}")
        print(f"Model: {self.model.model_name}")
        print(f"{'='*60}")
        print(f"Overall Accuracy: {self.results['accuracy']:.4f}")
        print(f"Macro Precision:  {self.results['precision_macro']:.4f}")
        print(f"Macro Recall:     {self.results['recall_macro']:.4f}")
        print(f"Macro F1-Score:   {self.results['f1_macro']:.4f}")
        print()
        
        print("Per-Class Metrics:")
        print("-" * 60)
        for i, class_name in enumerate(self.class_names):
            print(f"{class_name:>8}: "
                  f"P={self.results['precision_per_class'][i]:.3f} "
                  f"R={self.results['recall_per_class'][i]:.3f} "
                  f"F1={self.results['f1_per_class'][i]:.3f} "
                  f"S={self.results['support_per_class'][i]}")
'''

print("Evaluation module (src/evaluation/metrics.py):")
print(evaluation_py[:3000] + "..." if len(evaluation_py) > 3000 else evaluation_py)