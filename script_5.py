# Create preprocessing module
preprocessing_py = '''"""
Data preprocessing module for HAM10000 dataset.
"""
import numpy as np
import pandas as pd
from PIL import Image
import cv2
from pathlib import Path
from typing import Tuple, List, Optional
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.utils import resample
import tensorflow as tf
from tensorflow.keras.utils import to_categorical
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from ..utils import get_logger, DATASET_CONFIG, AUGMENTATION_CONFIG, RANDOM_SEED

logger = get_logger(__name__)

class HAM10000Preprocessor:
    """HAM10000 dataset preprocessor."""
    
    def __init__(self, image_size: Tuple[int, int] = (224, 224)):
        """
        Initialize preprocessor.
        
        Args:
            image_size: Target image size (height, width)
        """
        self.image_size = image_size
        self.label_encoder = LabelEncoder()
        self.classes = DATASET_CONFIG['classes']
        
    def load_image(self, image_path: str) -> np.ndarray:
        """
        Load and preprocess a single image.
        
        Args:
            image_path: Path to the image file
            
        Returns:
            Preprocessed image as numpy array
        """
        try:
            # Load image using PIL
            img = Image.open(image_path)
            
            # Convert to RGB if needed
            if img.mode != 'RGB':
                img = img.convert('RGB')
            
            # Resize image
            img = img.resize(self.image_size, Image.LANCZOS)
            
            # Convert to numpy array and normalize to [0, 1]
            img_array = np.array(img, dtype=np.float32) / 255.0
            
            return img_array
            
        except Exception as e:
            logger.error(f"Error loading image {image_path}: {e}")
            # Return black image as fallback
            return np.zeros((*self.image_size, 3), dtype=np.float32)
    
    def load_images_batch(self, image_paths: List[str], batch_size: int = 100) -> np.ndarray:
        """
        Load multiple images in batches.
        
        Args:
            image_paths: List of image file paths
            batch_size: Number of images to process at once
            
        Returns:
            Array of loaded images
        """
        logger.info(f"Loading {len(image_paths)} images...")
        
        images = []
        for i in range(0, len(image_paths), batch_size):
            batch_paths = image_paths[i:i + batch_size]
            batch_images = [self.load_image(path) for path in batch_paths]
            images.extend(batch_images)
            
            if (i + batch_size) % (batch_size * 10) == 0:
                logger.info(f"Loaded {i + batch_size}/{len(image_paths)} images")
        
        return np.array(images)
    
    def encode_labels(self, labels: List[str]) -> Tuple[np.ndarray, np.ndarray]:
        """
        Encode string labels to integers and one-hot vectors.
        
        Args:
            labels: List of string labels
            
        Returns:
            Tuple of (integer_labels, one_hot_labels)
        """
        # Fit label encoder
        self.label_encoder.fit(self.classes)
        
        # Transform labels
        integer_labels = self.label_encoder.transform(labels)
        one_hot_labels = to_categorical(integer_labels, num_classes=len(self.classes))
        
        return integer_labels, one_hot_labels
    
    def balance_dataset(self, df: pd.DataFrame, method: str = 'oversample') -> pd.DataFrame:
        """
        Balance the dataset using specified method.
        
        Args:
            df: DataFrame with samples
            method: Balancing method ('oversample', 'undersample', 'class_weights')
            
        Returns:
            Balanced DataFrame
        """
        logger.info(f"Balancing dataset using {method} method")
        logger.info(f"Original class distribution:\\n{df['dx'].value_counts()}")
        
        if method == 'oversample':
            # Oversample minority classes to match majority class
            class_counts = df['dx'].value_counts()
            max_count = class_counts.max()
            
            balanced_dfs = []
            for class_name in self.classes:
                class_df = df[df['dx'] == class_name]
                if len(class_df) < max_count:
                    # Oversample this class
                    oversampled_df = resample(
                        class_df,
                        replace=True,
                        n_samples=max_count,
                        random_state=RANDOM_SEED
                    )
                    balanced_dfs.append(oversampled_df)
                else:
                    balanced_dfs.append(class_df)
            
            balanced_df = pd.concat(balanced_dfs, ignore_index=True)
            
        elif method == 'undersample':
            # Undersample majority classes to match minority class
            class_counts = df['dx'].value_counts()
            min_count = class_counts.min()
            
            balanced_dfs = []
            for class_name in self.classes:
                class_df = df[df['dx'] == class_name]
                if len(class_df) > min_count:
                    # Undersample this class
                    undersampled_df = resample(
                        class_df,
                        replace=False,
                        n_samples=min_count,
                        random_state=RANDOM_SEED
                    )
                    balanced_dfs.append(undersampled_df)
                else:
                    balanced_dfs.append(class_df)
            
            balanced_df = pd.concat(balanced_dfs, ignore_index=True)
            
        else:  # class_weights - return original df, weights will be computed separately
            balanced_df = df
        
        # Shuffle the balanced dataset
        balanced_df = balanced_df.sample(frac=1, random_state=RANDOM_SEED).reset_index(drop=True)
        
        logger.info(f"Balanced class distribution:\\n{balanced_df['dx'].value_counts()}")
        
        return balanced_df
    
    def compute_class_weights(self, labels: np.ndarray) -> dict:
        """
        Compute class weights for handling imbalanced data.
        
        Args:
            labels: Integer-encoded labels
            
        Returns:
            Dictionary of class weights
        """
        from sklearn.utils.class_weight import compute_class_weight
        
        classes = np.unique(labels)
        class_weights = compute_class_weight(
            'balanced',
            classes=classes,
            y=labels
        )
        
        weight_dict = {i: weight for i, weight in enumerate(class_weights)}
        logger.info(f"Computed class weights: {weight_dict}")
        
        return weight_dict
    
    def create_train_val_test_split(
        self, 
        X: np.ndarray, 
        y: np.ndarray, 
        test_size: float = 0.2,
        val_size: float = 0.2
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """
        Create train/validation/test splits.
        
        Args:
            X: Input features (images)
            y: Target labels
            test_size: Fraction for test set
            val_size: Fraction for validation set (from remaining data)
            
        Returns:
            Tuple of (X_train, X_val, X_test, y_train, y_val, y_test)
        """
        logger.info(f"Creating train/val/test splits (test={test_size}, val={val_size})")
        
        # First split: separate test set
        X_temp, X_test, y_temp, y_test = train_test_split(
            X, y, test_size=test_size, stratify=y, random_state=RANDOM_SEED
        )
        
        # Second split: separate train and validation from remaining data
        val_size_adjusted = val_size / (1 - test_size)
        X_train, X_val, y_train, y_val = train_test_split(
            X_temp, y_temp, test_size=val_size_adjusted, 
            stratify=y_temp, random_state=RANDOM_SEED
        )
        
        logger.info(f"Split sizes - Train: {len(X_train)}, Val: {len(X_val)}, Test: {len(X_test)}")
        
        return X_train, X_val, X_test, y_train, y_val, y_test
    
    def create_data_generators(
        self, 
        X_train: np.ndarray, 
        y_train: np.ndarray,
        X_val: np.ndarray, 
        y_val: np.ndarray,
        batch_size: int = 32
    ) -> Tuple[tf.keras.utils.Sequence, tf.keras.utils.Sequence]:
        """
        Create data generators with augmentation.
        
        Args:
            X_train: Training images
            y_train: Training labels
            X_val: Validation images
            y_val: Validation labels
            batch_size: Batch size for generators
            
        Returns:
            Tuple of (train_generator, val_generator)
        """
        # Training data generator with augmentation
        train_datagen = ImageDataGenerator(
            rotation_range=AUGMENTATION_CONFIG['rotation_range'],
            width_shift_range=AUGMENTATION_CONFIG['width_shift_range'],
            height_shift_range=AUGMENTATION_CONFIG['height_shift_range'],
            shear_range=AUGMENTATION_CONFIG['shear_range'],
            zoom_range=AUGMENTATION_CONFIG['zoom_range'],
            horizontal_flip=AUGMENTATION_CONFIG['horizontal_flip'],
            vertical_flip=AUGMENTATION_CONFIG['vertical_flip'],
            fill_mode=AUGMENTATION_CONFIG['fill_mode'],
            brightness_range=AUGMENTATION_CONFIG['brightness_range'],
            channel_shift_range=AUGMENTATION_CONFIG['channel_shift_range']
        )
        
        # Validation data generator (no augmentation)
        val_datagen = ImageDataGenerator()
        
        # Create generators
        train_generator = train_datagen.flow(
            X_train, y_train,
            batch_size=batch_size,
            shuffle=True,
            seed=RANDOM_SEED
        )
        
        val_generator = val_datagen.flow(
            X_val, y_val,
            batch_size=batch_size,
            shuffle=False,
            seed=RANDOM_SEED
        )
        
        return train_generator, val_generator

def prepare_ham10000_data(
    csv_path: str,
    image_size: Tuple[int, int] = (224, 224),
    balance_method: str = 'oversample'
) -> dict:
    """
    Complete data preparation pipeline for HAM10000.
    
    Args:
        csv_path: Path to the prepared CSV file
        image_size: Target image size
        balance_method: Method for balancing dataset
        
    Returns:
        Dictionary containing prepared data splits and metadata
    """
    logger.info("Starting HAM10000 data preparation pipeline...")
    
    # Load CSV
    df = pd.read_csv(csv_path)
    logger.info(f"Loaded {len(df)} samples from {csv_path}")
    
    # Initialize preprocessor
    preprocessor = HAM10000Preprocessor(image_size=image_size)
    
    # Balance dataset if needed
    if balance_method in ['oversample', 'undersample']:
        df = preprocessor.balance_dataset(df, method=balance_method)
    
    # Load images
    X = preprocessor.load_images_batch(df['image_path'].tolist())
    
    # Encode labels
    integer_labels, y = preprocessor.encode_labels(df['dx'].tolist())
    
    # Create splits
    X_train, X_val, X_test, y_train, y_val, y_test = preprocessor.create_train_val_test_split(
        X, y, 
        test_size=DATASET_CONFIG['test_split'],
        val_size=DATASET_CONFIG['validation_split']
    )
    
    # Compute class weights if using that method
    class_weights = None
    if balance_method == 'class_weights':
        class_weights = preprocessor.compute_class_weights(
            np.argmax(y_train, axis=1)
        )
    
    # Create data generators
    train_gen, val_gen = preprocessor.create_data_generators(
        X_train, y_train, X_val, y_val, 
        batch_size=DATASET_CONFIG['batch_size']
    )
    
    result = {
        'X_train': X_train,
        'X_val': X_val,
        'X_test': X_test,
        'y_train': y_train,
        'y_val': y_val,
        'y_test': y_test,
        'train_generator': train_gen,
        'val_generator': val_gen,
        'class_weights': class_weights,
        'label_encoder': preprocessor.label_encoder,
        'classes': preprocessor.classes,
        'preprocessor': preprocessor
    }
    
    logger.info("Data preparation completed successfully!")
    
    return result
'''

print("Data preprocessing module (src/data/preprocessing.py):")
print(preprocessing_py[:2000] + "..." if len(preprocessing_py) > 2000 else preprocessing_py)
print("\n" + "="*50 + "\n")