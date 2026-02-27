DeepForecastBench
Overview

DeepForecastBench is a modular and reproducible deep learning benchmarking framework designed specifically for time-series forecasting. The framework provides a structured experimental pipeline for model development, evaluation, and statistical comparison.

It enables rigorous benchmarking of forecasting architectures through:

Modular model integration

Controlled preprocessing pipelines

Unified training workflows

Statistical validation of performance differences

Reproducible experiment configuration

The framework is domain-agnostic but includes financial time-series forecasting as a primary application focus.

Scientific Motivation

Time-series forecasting research often suffers from:

Inconsistent preprocessing pipelines

Lack of standardized benchmarking

Absence of statistical validation

Limited reproducibility

DeepForecastBench addresses these challenges by providing a unified architecture that separates:

Data preprocessing

Sequence construction

Model definition

Training workflow

Evaluation metrics

Statistical significance testing

This design promotes fair model comparison and reproducible experimentation.

Key Features

Modular architecture for easy model extension

Reproducible configuration-driven experimentation

Integrated statistical evaluation module

Unified pipeline for data-to-result execution

Visualization utilities for result interpretation

Structured benchmarking for time-series deep learning

Software Architecture

The framework follows a layered modular structure:

DeepForecastBench/
│
├── deepforecastbench/
│   ├── config.py
│   ├── data_loader.py
│   ├── preprocessing.py
│   ├── sequence.py
│   ├── models.py
│   ├── factory.py
│   ├── training.py
│   ├── evaluation.py
│   ├── statistics.py
│   ├── visualization.py
│   └── pipeline.py
│
├── examples/
│   └── run_adani.py
│
├── requirements.txt
├── setup.py
└── .gitignore

The pipeline ensures strict separation of concerns, improving maintainability and extensibility.

Installation
Clone Repository
git clone https://github.com/gurpreet-1309/DeepForecastBench.git
cd DeepForecastBench
Create Virtual Environment (Recommended)
python -m venv venv
venv\Scripts\activate
Install Dependencies
pip install -r requirements.txt
Usage

Run the example financial forecasting experiment:

python examples/run_adani.py

The framework executes:

Data loading

Preprocessing

Sequence generation

Model training

Performance evaluation

Statistical validation

Reproducibility

Experiments are configuration-driven via config.py

Hyperparameters and random seeds can be explicitly defined

Modular pipeline ensures consistent experimental structure

All dependencies are listed in requirements.txt

Version

Current Version: v1.0

License

This project is released under the MIT License.

Citation

If you use DeepForecastBench in academic research, please cite:

DeepForecastBench: A Modular Reproducible Benchmarking Framework for Deep Learning-Based Time-Series Forecasting. (SoftwareX submission under preparation)

Availability

Source code is publicly available at:

https://github.com/gurpreet-1309/DeepForecastBench