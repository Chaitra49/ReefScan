from setuptools import setup, find_packages

setup(
    name="reefscan",
    version="1.0.0",
    description="AI-Driven Coral Reef Health Monitoring — India ",
    packages=find_packages(),
    python_requires=">=3.9",
    install_requires=[
        "sentinelsat",
        "rasterio>=1.3",
        "geopandas>=0.14",
        "shapely>=2.0",
        "numpy>=1.24",
        "pandas>=2.0",
        "scikit-learn>=1.4",
        "scikit-image>=0.21",
        "matplotlib>=3.7",
        "scipy>=1.10",
    ],
    extras_require={
        "xgb": ["xgboost>=2.0"],
        "dev": ["pytest>=7.0", "black", "isort", "flake8"],
    },
    entry_points={
        "console_scripts": [
            "reefscan=reefscan.main:main",
        ],
    },
    classifiers=[
        "Programming Language :: Python :: 3",
        "Topic :: Scientific/Engineering :: GIS",
        "Topic :: Scientific/Engineering :: Artificial Intelligence",
    ],
)
