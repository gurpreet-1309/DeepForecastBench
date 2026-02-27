from setuptools import setup, find_packages

setup(
    name="deepforecastbench",
    version="1.0.0",
    description="Deep learning benchmarking framework for financial time-series forecasting",
    author="Gurpreet Singh",
    packages=find_packages(),
    install_requires=[
        "numpy",
        "pandas",
        "yfinance",
        "scikit-learn",
        "matplotlib",
        "scipy",
        "tensorflow"
    ],
    python_requires=">=3.9"
)