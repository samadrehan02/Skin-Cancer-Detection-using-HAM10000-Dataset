# Create data download module
download_py = '''"""
Data download module for HAM10000 dataset from Kaggle.
"""
import os
import zipfile
import pandas as pd
import numpy as np
from pathlib import Path
from PIL import Image
import subprocess
import sys
from typing import Tuple, Optional
from ..utils import get_logger, DATASET_CONFIG, DATA_DIR

logger = get_logger(__name__)

def setup_kaggle_api():
    """Set up Kaggle API credentials."""
    kaggle_dir = Path.home() / '.kaggle'
    kaggle_dir.mkdir(exist_ok=True)
    
    kaggle_json_path = kaggle_dir / 'kaggle.json'
    
    if not kaggle_json_path.exists():
        logger.error("Kaggle API key not found. Please:")
        logger.error("1. Download kaggle.json from your Kaggle account")
        logger.error("2. Place it in ~/.kaggle/kaggle.json")
        logger.error("3. Run: chmod 600 ~/.kaggle/kaggle.json")
        return False
    
    # Set proper permissions
    os.chmod(kaggle_json_path, 0o600)
    return True

def download_ham10000(force_download: bool = False) -> Path:
    """
    Download HAM10000 dataset from Kaggle.
    
    Args:
        force_download: Whether to force re-download even if data exists
        
    Returns:
        Path to the downloaded data directory
    """
    if not setup_kaggle_api():
        raise RuntimeError("Kaggle API setup failed")
    
    dataset_dir = DATA_DIR / "ham10000"
    
    if dataset_dir.exists() and not force_download:
        logger.info(f"Dataset already exists at {dataset_dir}")
        return dataset_dir
    
    logger.info("Downloading HAM10000 dataset from Kaggle...")
    
    try:
        # Download using kaggle CLI
        cmd = [
            "kaggle", "datasets", "download", 
            "-d", DATASET_CONFIG['name'],
            "-p", str(DATA_DIR),
            "--unzip"
        ]
        
        result = subprocess.run(cmd, capture_output=True, text=True, check=True)
        logger.info("Download completed successfully")
        
        # The dataset is extracted to a folder, find it
        extracted_folders = [d for d in DATA_DIR.iterdir() if d.is_dir()]
        if not extracted_folders:
            raise FileNotFoundError("No extracted folders found")
            
        # Rename to standard name if needed
        source_dir = extracted_folders[0]
        if source_dir.name != "ham10000":
            source_dir.rename(dataset_dir)
        else:
            dataset_dir = source_dir
            
        return dataset_dir
        
    except subprocess.CalledProcessError as e:
        logger.error(f"Failed to download dataset: {e}")
        logger.error(f"stdout: {e.stdout}")
        logger.error(f"stderr: {e.stderr}")
        raise
    except Exception as e:
        logger.error(f"Unexpected error during download: {e}")
        raise

def load_metadata(data_dir: Path) -> pd.DataFrame:
    """
    Load HAM10000 metadata CSV file.
    
    Args:
        data_dir: Path to the data directory
        
    Returns:
        DataFrame containing metadata
    """
    metadata_path = data_dir / "HAM10000_metadata.csv"
    
    if not metadata_path.exists():
        raise FileNotFoundError(f"Metadata file not found: {metadata_path}")
    
    logger.info(f"Loading metadata from {metadata_path}")
    df = pd.read_csv(metadata_path)
    
    logger.info(f"Loaded {len(df)} samples")
    logger.info(f"Class distribution:\\n{df['dx'].value_counts()}")
    
    return df

def create_image_paths(df: pd.DataFrame, data_dir: Path) -> pd.DataFrame:
    """
    Add image file paths to the metadata DataFrame.
    
    Args:
        df: Metadata DataFrame
        data_dir: Path to the data directory
        
    Returns:
        DataFrame with added 'image_path' column
    """
    logger.info("Creating image file paths...")
    
    # Find all image directories
    image_dirs = [
        data_dir / "HAM10000_images_part_1",
        data_dir / "HAM10000_images_part_2"
    ]
    
    # Create mapping of image_id to file path
    image_paths = {}
    
    for img_dir in image_dirs:
        if img_dir.exists():
            for img_file in img_dir.glob("*.jpg"):
                image_id = img_file.stem
                image_paths[image_id] = str(img_file)
    
    logger.info(f"Found {len(image_paths)} image files")
    
    # Map paths to DataFrame
    df = df.copy()
    df['image_path'] = df['image_id'].map(image_paths)
    
    # Filter out samples without images
    missing_images = df['image_path'].isna().sum()
    if missing_images > 0:
        logger.warning(f"Removing {missing_images} samples without corresponding images")
        df = df.dropna(subset=['image_path'])
    
    logger.info(f"Final dataset size: {len(df)} samples")
    return df

def verify_images(df: pd.DataFrame, sample_size: int = 100) -> pd.DataFrame:
    """
    Verify that image files can be loaded properly.
    
    Args:
        df: DataFrame with image paths
        sample_size: Number of images to verify
        
    Returns:
        DataFrame with verified image paths
    """
    logger.info(f"Verifying {min(sample_size, len(df))} images...")
    
    sample_df = df.sample(n=min(sample_size, len(df)), random_state=42)
    valid_paths = []
    
    for _, row in sample_df.iterrows():
        try:
            with Image.open(row['image_path']) as img:
                # Just try to load the image
                img.verify()
            valid_paths.append(row['image_path'])
        except Exception as e:
            logger.warning(f"Invalid image {row['image_path']}: {e}")
    
    logger.info(f"Verified {len(valid_paths)}/{len(sample_df)} images successfully")
    
    if len(valid_paths) / len(sample_df) < 0.95:
        logger.warning("More than 5% of images failed verification!")
    
    return df

def prepare_dataset() -> pd.DataFrame:
    """
    Complete pipeline to download and prepare HAM10000 dataset.
    
    Returns:
        Prepared DataFrame with metadata and image paths
    """
    logger.info("Starting HAM10000 dataset preparation...")
    
    # Download dataset
    data_dir = download_ham10000()
    
    # Load metadata
    df = load_metadata(data_dir)
    
    # Add image paths
    df = create_image_paths(df, data_dir)
    
    # Verify images (sample)
    df = verify_images(df, sample_size=100)
    
    # Save prepared dataset
    output_path = DATA_DIR / "ham10000_prepared.csv"
    df.to_csv(output_path, index=False)
    logger.info(f"Saved prepared dataset to {output_path}")
    
    return df
'''

print("Data download module (src/data/download.py):")
print(download_py[:2000] + "..." if len(download_py) > 2000 else download_py)
print("\n" + "="*50 + "\n")