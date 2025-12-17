---
title: Game of Thrones House Predictor
emoji: 🐉
colorFrom: blue
colorTo: purple
sdk: gradio
sdk_version: 5.9.1
app_file: app_gradio.py
pinned: false
---

# Game of Thrones House Predictor 🐉

This is a machine learning model that predicts which House a Game of Thrones character belongs to based on their attributes and personality traits.

## Features
- Predict house affiliation based on character traits
- Interactive Gradio interface
- Trained using Azure Machine Learning
- LogisticRegression model with preprocessing pipeline

## Model Details
- **Algorithm**: Logistic Regression with OneHotEncoder preprocessing
- **Training Framework**: scikit-learn
- **Deployment**: Gradio on HuggingFace Spaces
- **Features**: Character attributes (region, role, alignment, skills, traits)

## Usage
Simply fill in the character attributes and click "Predict House" to see which house they would belong to!

## Houses Supported
- Stark
- Lannister
- Targaryen
- And more...

Created as part of MLOps exam project using Azure Machine Learning.
