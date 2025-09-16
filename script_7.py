# Create AlexNet model
alexnet_py = '''"""
AlexNet model implementation for skin cancer detection.
"""
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
from typing import Tuple
from .base_model import BaseModel
from ..utils import get_logger

logger = get_logger(__name__)

class AlexNet(BaseModel):
    """AlexNet model implementation adapted for skin cancer detection."""
    
    def __init__(
        self,
        input_shape: Tuple[int, int, int] = (224, 224, 3),
        num_classes: int = 7,
        dropout_rate: float = 0.5,
        local_response_norm: bool = True
    ):
        """
        Initialize AlexNet model.
        
        Args:
            input_shape: Input image shape
            num_classes: Number of output classes
            dropout_rate: Dropout rate for fully connected layers
            local_response_norm: Whether to use local response normalization
        """
        super().__init__(input_shape, num_classes, "AlexNet")
        self.dropout_rate = dropout_rate
        self.local_response_norm = local_response_norm
        
    def build_model(self) -> keras.Model:
        """Build AlexNet architecture."""
        logger.info(f"Building {self.model_name} model...")
        
        model = keras.Sequential()
        
        # Input layer
        model.add(layers.Input(shape=self.input_shape))
        
        # First convolutional layer
        model.add(layers.Conv2D(96, (11, 11), strides=4, activation='relu', padding='valid'))
        if self.local_response_norm:
            model.add(layers.Lambda(tf.nn.local_response_normalization))
        model.add(layers.MaxPooling2D((3, 3), strides=2))
        
        # Second convolutional layer
        model.add(layers.Conv2D(256, (5, 5), strides=1, activation='relu', padding='same'))
        if self.local_response_norm:
            model.add(layers.Lambda(tf.nn.local_response_normalization))
        model.add(layers.MaxPooling2D((3, 3), strides=2))
        
        # Third convolutional layer
        model.add(layers.Conv2D(384, (3, 3), strides=1, activation='relu', padding='same'))
        
        # Fourth convolutional layer
        model.add(layers.Conv2D(384, (3, 3), strides=1, activation='relu', padding='same'))
        
        # Fifth convolutional layer
        model.add(layers.Conv2D(256, (3, 3), strides=1, activation='relu', padding='same'))
        model.add(layers.MaxPooling2D((3, 3), strides=2))
        
        # Flatten
        model.add(layers.Flatten())
        
        # First fully connected layer
        model.add(layers.Dense(4096, activation='relu'))
        model.add(layers.Dropout(self.dropout_rate))
        
        # Second fully connected layer
        model.add(layers.Dense(4096, activation='relu'))
        model.add(layers.Dropout(self.dropout_rate))
        
        # Output layer
        model.add(layers.Dense(self.num_classes, activation='softmax'))
        
        logger.info(f"{self.model_name} architecture built successfully")
        return model

class AlexNetLight(BaseModel):
    """Lighter version of AlexNet for smaller datasets."""
    
    def __init__(
        self,
        input_shape: Tuple[int, int, int] = (224, 224, 3),
        num_classes: int = 7,
        dropout_rate: float = 0.5
    ):
        """Initialize AlexNet Light model."""
        super().__init__(input_shape, num_classes, "AlexNet_Light")
        self.dropout_rate = dropout_rate
        
    def build_model(self) -> keras.Model:
        """Build lighter AlexNet architecture."""
        logger.info(f"Building {self.model_name} model...")
        
        model = keras.Sequential([
            layers.Input(shape=self.input_shape),
            
            # First convolutional block
            layers.Conv2D(64, (11, 11), strides=2, activation='relu', padding='valid'),
            layers.MaxPooling2D((2, 2)),
            
            # Second convolutional block
            layers.Conv2D(128, (5, 5), activation='relu', padding='same'),
            layers.MaxPooling2D((2, 2)),
            
            # Third convolutional block
            layers.Conv2D(256, (3, 3), activation='relu', padding='same'),
            layers.Conv2D(256, (3, 3), activation='relu', padding='same'),
            layers.MaxPooling2D((2, 2)),
            
            # Flatten and dense layers
            layers.Flatten(),
            layers.Dense(1024, activation='relu'),
            layers.Dropout(self.dropout_rate),
            layers.Dense(512, activation='relu'),
            layers.Dropout(self.dropout_rate),
            layers.Dense(self.num_classes, activation='softmax')
        ])
        
        logger.info(f"{self.model_name} architecture built successfully")
        return model
'''

print("AlexNet model (src/models/alexnet.py):")
print(alexnet_py)
print("\n" + "="*50 + "\n")

# Create DenseNet model
densenet_py = '''"""
DenseNet model implementation for skin cancer detection.
"""
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
from typing import Tuple
from .base_model import BaseModel
from ..utils import get_logger

logger = get_logger(__name__)

class DenseNet(BaseModel):
    """DenseNet model implementation."""
    
    def __init__(
        self,
        input_shape: Tuple[int, int, int] = (224, 224, 3),
        num_classes: int = 7,
        growth_rate: int = 32,
        depth: int = 40,
        compression: float = 0.5,
        dropout_rate: float = 0.0
    ):
        """
        Initialize DenseNet model.
        
        Args:
            input_shape: Input image shape
            num_classes: Number of output classes
            growth_rate: Growth rate (k) of the network
            depth: Total number of layers
            compression: Compression factor for transition layers
            dropout_rate: Dropout rate
        """
        super().__init__(input_shape, num_classes, "DenseNet")
        self.growth_rate = growth_rate
        self.depth = depth
        self.compression = compression
        self.dropout_rate = dropout_rate
        
        # Calculate layers per block
        if (depth - 4) % 3 != 0:
            raise ValueError("Depth should be 3n+4")
        self.layers_per_block = (depth - 4) // 3
        
    def conv_block(self, x, growth_rate, name):
        """A building block for a dense block."""
        x1 = layers.BatchNormalization(name=name + '_0_bn')(x)
        x1 = layers.ReLU(name=name + '_0_relu')(x1)
        x1 = layers.Conv2D(4 * growth_rate, 1, use_bias=False, name=name + '_1_conv')(x1)
        
        if self.dropout_rate > 0:
            x1 = layers.Dropout(self.dropout_rate)(x1)
            
        x1 = layers.BatchNormalization(name=name + '_1_bn')(x1)
        x1 = layers.ReLU(name=name + '_1_relu')(x1)
        x1 = layers.Conv2D(growth_rate, 3, padding='same', use_bias=False, name=name + '_2_conv')(x1)
        
        if self.dropout_rate > 0:
            x1 = layers.Dropout(self.dropout_rate)(x1)
            
        x = layers.Concatenate(name=name + '_concat')([x, x1])
        return x
    
    def dense_block(self, x, blocks, name):
        """A dense block."""
        for i in range(blocks):
            x = self.conv_block(x, self.growth_rate, name=name + f'_block{i}')
        return x
    
    def transition_block(self, x, compression, name):
        """A transition block."""
        x = layers.BatchNormalization(name=name + '_bn')(x)
        x = layers.ReLU(name=name + '_relu')(x)
        x = layers.Conv2D(
            int(keras.backend.int_shape(x)[-1] * compression), 
            1, use_bias=False, name=name + '_conv'
        )(x)
        x = layers.AveragePooling2D(2, strides=2, name=name + '_pool')(x)
        return x
        
    def build_model(self) -> keras.Model:
        """Build DenseNet architecture."""
        logger.info(f"Building {self.model_name} model...")
        
        inputs = layers.Input(shape=self.input_shape)
        
        # Initial convolution
        x = layers.ZeroPadding2D(padding=((3, 3), (3, 3)))(inputs)
        x = layers.Conv2D(64, 7, strides=2, use_bias=False, name='conv1/conv')(x)
        x = layers.BatchNormalization(name='conv1/bn')(x)
        x = layers.ReLU(name='conv1/relu')(x)
        x = layers.ZeroPadding2D(padding=((1, 1), (1, 1)))(x)
        x = layers.MaxPooling2D(3, strides=2, name='pool1')(x)
        
        # Dense blocks
        for block_idx in range(3):
            x = self.dense_block(x, self.layers_per_block, name=f'conv{block_idx + 2}')
            if block_idx != 2:  # No transition after last block
                x = self.transition_block(x, self.compression, name=f'pool{block_idx + 2}')
        
        # Final batch norm
        x = layers.BatchNormalization(name='bn')(x)
        x = layers.ReLU(name='relu')(x)
        
        # Global average pooling
        x = layers.GlobalAveragePooling2D(name='avg_pool')(x)
        
        # Classification layer
        outputs = layers.Dense(self.num_classes, activation='softmax', name='fc')(x)
        
        model = keras.Model(inputs, outputs, name='densenet')
        
        logger.info(f"{self.model_name} architecture built successfully")
        return model

class DenseNetLight(BaseModel):
    """Lighter version of DenseNet for faster training."""
    
    def __init__(
        self,
        input_shape: Tuple[int, int, int] = (224, 224, 3),
        num_classes: int = 7,
        growth_rate: int = 16,
        dropout_rate: float = 0.2
    ):
        """Initialize DenseNet Light model."""
        super().__init__(input_shape, num_classes, "DenseNet_Light")
        self.growth_rate = growth_rate
        self.dropout_rate = dropout_rate
        
    def dense_block(self, x, filters, name):
        """Simple dense block."""
        for i in range(2):
            x1 = layers.BatchNormalization()(x)
            x1 = layers.ReLU()(x1)
            x1 = layers.Conv2D(filters, 3, padding='same')(x1)
            if self.dropout_rate > 0:
                x1 = layers.Dropout(self.dropout_rate)(x1)
            x = layers.concatenate([x, x1])
        return x
        
    def build_model(self) -> keras.Model:
        """Build lighter DenseNet architecture."""
        logger.info(f"Building {self.model_name} model...")
        
        inputs = layers.Input(shape=self.input_shape)
        
        # Initial convolution
        x = layers.Conv2D(64, 7, strides=2, padding='same')(inputs)
        x = layers.BatchNormalization()(x)
        x = layers.ReLU()(x)
        x = layers.MaxPooling2D(3, strides=2, padding='same')(x)
        
        # Dense blocks with transitions
        x = self.dense_block(x, self.growth_rate, 'block1')
        x = layers.Conv2D(128, 1)(x)
        x = layers.AveragePooling2D(2)(x)
        
        x = self.dense_block(x, self.growth_rate, 'block2')
        x = layers.Conv2D(256, 1)(x)
        x = layers.AveragePooling2D(2)(x)
        
        x = self.dense_block(x, self.growth_rate, 'block3')
        
        # Global average pooling and classification
        x = layers.GlobalAveragePooling2D()(x)
        outputs = layers.Dense(self.num_classes, activation='softmax')(x)
        
        model = keras.Model(inputs, outputs, name='densenet_light')
        
        logger.info(f"{self.model_name} architecture built successfully")
        return model
'''

print("DenseNet model (src/models/densenet.py):")
print(densenet_py[:2000] + "..." if len(densenet_py) > 2000 else densenet_py)