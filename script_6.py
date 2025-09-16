# Create base model class
base_model_py = '''"""
Base model class for skin cancer detection models.
"""
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, Model, Sequential
from abc import ABC, abstractmethod
from typing import Tuple, Dict, Any, Optional
from ..utils import get_logger, RANDOM_SEED

logger = get_logger(__name__)

# Set random seeds for reproducibility
tf.random.set_seed(RANDOM_SEED)

class BaseModel(ABC):
    """Abstract base class for all skin cancer detection models."""
    
    def __init__(
        self, 
        input_shape: Tuple[int, int, int] = (224, 224, 3),
        num_classes: int = 7,
        model_name: str = "BaseModel"
    ):
        """
        Initialize base model.
        
        Args:
            input_shape: Input image shape (height, width, channels)
            num_classes: Number of output classes
            model_name: Name of the model
        """
        self.input_shape = input_shape
        self.num_classes = num_classes
        self.model_name = model_name
        self.model = None
        self._compiled = False
        
    @abstractmethod
    def build_model(self) -> keras.Model:
        """Build the model architecture. Must be implemented by subclasses."""
        pass
    
    def compile_model(
        self,
        optimizer: str = 'adam',
        learning_rate: float = 0.001,
        loss: str = 'categorical_crossentropy',
        metrics: list = None
    ) -> None:
        """
        Compile the model.
        
        Args:
            optimizer: Optimizer to use
            learning_rate: Learning rate for optimizer
            loss: Loss function
            metrics: List of metrics to track
        """
        if self.model is None:
            self.model = self.build_model()
        
        if metrics is None:
            metrics = ['accuracy']
            
        # Create optimizer with learning rate
        if optimizer == 'adam':
            opt = keras.optimizers.Adam(learning_rate=learning_rate)
        elif optimizer == 'sgd':
            opt = keras.optimizers.SGD(learning_rate=learning_rate, momentum=0.9)
        elif optimizer == 'rmsprop':
            opt = keras.optimizers.RMSprop(learning_rate=learning_rate)
        else:
            opt = optimizer
            
        self.model.compile(
            optimizer=opt,
            loss=loss,
            metrics=metrics
        )
        
        self._compiled = True
        logger.info(f"{self.model_name} compiled successfully")
        
    def get_model_summary(self) -> str:
        """Get model summary as string."""
        if self.model is None:
            self.model = self.build_model()
        
        summary_list = []
        self.model.summary(print_fn=lambda x: summary_list.append(x))
        return '\\n'.join(summary_list)
    
    def count_parameters(self) -> Dict[str, int]:
        """Count total and trainable parameters."""
        if self.model is None:
            self.model = self.build_model()
            
        total_params = self.model.count_params()
        trainable_params = sum([
            keras.backend.count_params(w) for w in self.model.trainable_weights
        ])
        non_trainable_params = total_params - trainable_params
        
        return {
            'total': total_params,
            'trainable': trainable_params,
            'non_trainable': non_trainable_params
        }
        
    def save_model(self, filepath: str) -> None:
        """Save the model."""
        if self.model is None:
            raise ValueError("Model not built yet")
        self.model.save(filepath)
        logger.info(f"Model saved to {filepath}")
        
    def load_model(self, filepath: str) -> None:
        """Load a saved model."""
        self.model = keras.models.load_model(filepath)
        self._compiled = True
        logger.info(f"Model loaded from {filepath}")
        
    @property
    def is_compiled(self) -> bool:
        """Check if model is compiled."""
        return self._compiled
        
    def __repr__(self) -> str:
        param_info = self.count_parameters()
        return (f"{self.model_name}(\\n"
                f"  input_shape={self.input_shape},\\n"
                f"  num_classes={self.num_classes},\\n"
                f"  parameters={param_info['total']:,}\\n"
                f")")

class ModelBuilder:
    """Factory class for building different model types."""
    
    @staticmethod
    def create_model(
        model_type: str,
        input_shape: Tuple[int, int, int] = (224, 224, 3),
        num_classes: int = 7,
        **kwargs
    ) -> BaseModel:
        """
        Create a model instance based on type.
        
        Args:
            model_type: Type of model ('sequential_cnn', 'alexnet', 'densenet')
            input_shape: Input shape for the model
            num_classes: Number of output classes
            **kwargs: Additional model-specific parameters
            
        Returns:
            Model instance
        """
        if model_type == 'sequential_cnn':
            from .sequential_cnn import SequentialCNN
            return SequentialCNN(input_shape, num_classes, **kwargs)
        elif model_type == 'alexnet':
            from .alexnet import AlexNet
            return AlexNet(input_shape, num_classes, **kwargs)
        elif model_type == 'densenet':
            from .densenet import DenseNet
            return DenseNet(input_shape, num_classes, **kwargs)
        else:
            raise ValueError(f"Unknown model type: {model_type}")
'''

print("Base model class (src/models/base_model.py):")
print(base_model_py[:2000] + "..." if len(base_model_py) > 2000 else base_model_py)
print("\n" + "="*50 + "\n")

# Create Sequential CNN model
sequential_cnn_py = '''"""
Sequential CNN model for skin cancer detection.
"""
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
from typing import Tuple
from .base_model import BaseModel
from ..utils import get_logger

logger = get_logger(__name__)

class SequentialCNN(BaseModel):
    """Sequential CNN model implementation."""
    
    def __init__(
        self,
        input_shape: Tuple[int, int, int] = (224, 224, 3),
        num_classes: int = 7,
        dropout_rate: float = 0.3,
        batch_norm: bool = True
    ):
        """
        Initialize Sequential CNN model.
        
        Args:
            input_shape: Input image shape
            num_classes: Number of output classes
            dropout_rate: Dropout rate for regularization
            batch_norm: Whether to use batch normalization
        """
        super().__init__(input_shape, num_classes, "Sequential_CNN")
        self.dropout_rate = dropout_rate
        self.batch_norm = batch_norm
        
    def build_model(self) -> keras.Model:
        """Build Sequential CNN architecture."""
        logger.info(f"Building {self.model_name} model...")
        
        model = keras.Sequential([
            # Input layer
            layers.Input(shape=self.input_shape),
            
            # First convolutional block
            layers.Conv2D(256, (3, 3), activation='relu', padding='same'),
        ])
        
        if self.batch_norm:
            model.add(layers.BatchNormalization())
            
        model.add(layers.MaxPooling2D((2, 2)))
        model.add(layers.Dropout(self.dropout_rate))
        
        # Second convolutional block
        model.add(layers.Conv2D(128, (3, 3), activation='relu', padding='same'))
        
        if self.batch_norm:
            model.add(layers.BatchNormalization())
            
        model.add(layers.MaxPooling2D((2, 2)))
        model.add(layers.Dropout(self.dropout_rate))
        
        # Third convolutional block
        model.add(layers.Conv2D(64, (3, 3), activation='relu', padding='same'))
        
        if self.batch_norm:
            model.add(layers.BatchNormalization())
            
        model.add(layers.MaxPooling2D((2, 2)))
        model.add(layers.Dropout(self.dropout_rate))
        
        # Fourth convolutional block
        model.add(layers.Conv2D(32, (3, 3), activation='relu', padding='same'))
        
        if self.batch_norm:
            model.add(layers.BatchNormalization())
            
        model.add(layers.MaxPooling2D((2, 2)))
        model.add(layers.Dropout(self.dropout_rate))
        
        # Global average pooling
        model.add(layers.GlobalAveragePooling2D())
        
        # Dense layers
        model.add(layers.Dense(128, activation='relu'))
        model.add(layers.Dropout(self.dropout_rate))
        
        model.add(layers.Dense(64, activation='relu'))
        model.add(layers.Dropout(self.dropout_rate))
        
        # Output layer
        model.add(layers.Dense(self.num_classes, activation='softmax'))
        
        logger.info(f"{self.model_name} architecture built successfully")
        return model
'''

print("Sequential CNN model (src/models/sequential_cnn.py):")
print(sequential_cnn_py)
print("\n" + "="*50 + "\n")