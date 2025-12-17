# Game of Thrones House Affiliation Prediction - MLOps Project

This project implements a complete MLOps pipeline for predicting Game of Thrones house affiliations based on character attributes using Azure Machine Learning.

## Project Structure

```
Mlop_exam/
├── data/
│   ├── raw/                    # Raw Excel data
│   └── processed/              # Processed CSV files
├── mltable/
│   └── got_persona_tabular/    # Azure ML MLTable structure
├── scripts/
│   └── convert_excel_to_csv.py # Data conversion script
├── components/
│   ├── components/             # Azure ML components
│   │   ├── dataprep/          # Data preparation component
│   │   ├── train/             # Training component with MLflow
│   │   └── evaluate/          # Evaluation component
│   └── environment/           # Azure ML environment definitions
├── pipelines/
│   ├── full-pipeline.yaml     # Complete MLOps pipeline
│   └── register-model.yaml    # Model registration pipeline
└── deployment/
    ├── app.py                 # FastAPI REST API
    ├── app_gradio.py          # Gradio interactive interface
    └── requirements.txt       # Deployment dependencies
```

## Features

- **Data Pipeline**: Automated data preparation with train/test split
- **Training**: LogisticRegression model with MLflow metrics logging
- **Evaluation**: Classification metrics with precision, recall, f1-score
- **Model Registration**: Using official Azure ML register_model component
- **Deployment**: FastAPI REST API and Gradio web interface
- **HuggingFace Space**: Public deployment at https://huggingface.co/spaces/ambufire/got-house-predictor

## Azure ML Pipeline

The pipeline consists of 4 stages:
1. **Data Preparation**: Split data into train/test sets (80/20)
2. **Training**: Train LogisticRegression model with MLflow logging
3. **Evaluation**: Generate classification metrics on test data
4. **Model Registration**: Register model using official component (v0.0.21)

### MLflow Metrics Logged:
- Accuracy
- F1-weighted score
- Per-class precision, recall, f1-score
- Macro averages

## Requirements

- Azure ML Workspace
- Python 3.10+
- Azure CLI with ML extension
- Dependencies: scikit-learn, pandas, mlflow, fastapi, gradio

## Usage

### Run Complete Pipeline
```bash
az ml job create --file pipelines/full-pipeline.yaml
```

### Run Gradio App Locally
```bash
cd deployment
python app_gradio.py
```

### Run FastAPI Server
```bash
cd deployment
python -m uvicorn app:app --port 8000
```

## Model Features (21 total)

- character_id, character_name
- region, primary_role, alignment, status, species
- honour_1to5, ruthlessness_1to5, intelligence_1to5, combat_skill_1to5, diplomacy_1to5, leadership_1to5
- trait_strategic, trait_impulsive, trait_charismatic, trait_vengeful, trait_loyal, trait_scheming
- feature_set_version

## Azure Resources

- **Workspace**: azure-ml-wc (West Europe)
- **Compute**: cpu-cluster (Standard_DS11_v2)
- **Data Asset**: got-persona-tabular:1
- **Model**: got-house-model
- **Components**: dataprep_got, train_got, evaluate_got

## Author

MLOps Exam Project - December 2025
