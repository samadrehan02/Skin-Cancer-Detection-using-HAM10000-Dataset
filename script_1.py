# Create requirements.txt
requirements = """# Core ML Libraries
tensorflow>=2.14.0
keras>=2.14.0
scikit-learn>=1.3.0
numpy>=1.24.0
pandas>=2.0.0

# Image Processing
pillow>=9.0.0
opencv-python>=4.8.0

# Data Visualization
matplotlib>=3.7.0
seaborn>=0.12.0
plotly>=5.15.0

# Data Download
kaggle>=1.5.0
gdown>=4.7.0

# Utilities
tqdm>=4.65.0
pyyaml>=6.0
click>=8.1.0

# Development Tools
pytest>=7.4.0
black>=23.0.0
flake8>=6.0.0

# Jupyter
jupyter>=1.0.0
ipywidgets>=8.0.0
"""

print("Requirements.txt:")
print(requirements)
print("\n" + "="*50 + "\n")

# Create setup.py
setup_py = """from setuptools import setup, find_packages

with open("README.md", "r", encoding="utf-8") as fh:
    long_description = fh.read()

with open("requirements.txt", "r", encoding="utf-8") as fh:
    requirements = [line.strip() for line in fh if line.strip() and not line.startswith("#")]

setup(
    name="skin-cancer-detection-ham10000",
    version="1.0.0",
    author="Your Name",
    author_email="your.email@domain.com",
    description="Multi-Architecture Skin Cancer Detection using HAM10000 Dataset",
    long_description=long_description,
    long_description_content_type="text/markdown",
    url="https://github.com/your-username/skin-cancer-detection-ham10000",
    packages=find_packages(),
    classifiers=[
        "Development Status :: 4 - Beta",
        "Intended Audience :: Science/Research",
        "License :: OSI Approved :: MIT License",
        "Operating System :: OS Independent",
        "Programming Language :: Python :: 3",
        "Programming Language :: Python :: 3.8",
        "Programming Language :: Python :: 3.9",
        "Programming Language :: Python :: 3.10",
        "Programming Language :: Python :: 3.11",
        "Topic :: Scientific/Engineering :: Artificial Intelligence",
        "Topic :: Scientific/Engineering :: Image Recognition",
    ],
    python_requires=">=3.8",
    install_requires=requirements,
    extras_require={
        "dev": ["pytest", "black", "flake8"],
    },
)
"""

print("Setup.py:")
print(setup_py)
print("\n" + "="*50 + "\n")

# Create .gitignore
gitignore = """# Byte-compiled / optimized / DLL files
__pycache__/
*.py[cod]
*$py.class

# C extensions
*.so

# Distribution / packaging
.Python
build/
develop-eggs/
dist/
downloads/
eggs/
.eggs/
lib/
lib64/
parts/
sdist/
var/
wheels/
*.egg-info/
.installed.cfg
*.egg
MANIFEST

# PyInstaller
*.manifest
*.spec

# Installer logs
pip-log.txt
pip-delete-this-directory.txt

# Unit test / coverage reports
htmlcov/
.tox/
.coverage
.coverage.*
.cache
nosetests.xml
coverage.xml
*.cover
.hypothesis/
.pytest_cache/

# Data and models
data/
*.h5
*.hdf5
*.pkl
*.pickle
*.csv
*.zip

# Jupyter Notebook
.ipynb_checkpoints

# pyenv
.python-version

# celery beat schedule file
celerybeat-schedule

# SageMath parsed files
*.sage.py

# Environments
.env
.venv
env/
venv/
ENV/
env.bak/
venv.bak/

# Spyder project settings
.spyderproject
.spyproject

# Rope project settings
.ropeproject

# mkdocs documentation
/site

# mypy
.mypy_cache/

# IDE
.vscode/
.idea/
*.swp
*.swo

# Kaggle credentials
kaggle.json

# Model outputs
results/models/*.h5
results/models/*.keras
results/plots/*.png
results/plots/*.jpg
results/metrics/*.json

# Logs
logs/
*.log
"""

print(".gitignore:")
print(gitignore)