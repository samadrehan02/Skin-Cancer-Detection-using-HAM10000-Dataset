# Create logger utility - fixed version
logger_py = '''"""
Logging utility for the project.
"""
import logging
import sys
from pathlib import Path
from .config import LOGGING_CONFIG, BASE_DIR

def setup_logger(name: str, log_file: str = None, level: str = 'INFO') -> logging.Logger:
    """
    Set up a logger with console and file handlers.
    
    Args:
        name: Logger name
        log_file: Log file path (optional)
        level: Logging level
        
    Returns:
        Configured logger
    """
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
    """Get or create a logger with default settings."""
    return setup_logger(name, LOGGING_CONFIG['log_file'], LOGGING_CONFIG['level'])
'''

print("Logger utility (src/utils/logger.py):")
print(logger_py)
print("\n" + "="*50 + "\n")

# Create __init__.py files for packages
init_files = {
    "src/__init__.py": "",
    "src/utils/__init__.py": "from .logger import get_logger, setup_logger\nfrom .config import *",
    "src/data/__init__.py": "",
    "src/models/__init__.py": "",
    "src/training/__init__.py": "",
    "src/evaluation/__init__.py": ""
}

for file_path, content in init_files.items():
    print(f"{file_path}:")
    print(content if content else "# Empty __init__.py file")
    print()

print("="*50 + "\n")