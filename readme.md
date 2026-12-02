# Drug Repurposing via Hierarchical Classification

A machine learning pipeline that predicts the Anatomical Therapeutic Chemical ATC Level 1 classification of a drug based on its molecular structure. By predicting the ATC code we can identify if a drug might fit into a new therapeutic class which is a strong signal for drug repurposing.

## Overview
This project utilizes the ChEMBL database to fetch small molecule drugs with known ATC classifications and SMILES strings. The SMILES strings are converted into 2048 bit Morgan Fingerprints using RDKit. We then train and compare five different machine learning models to predict the ATC Level 1 class. We also use SHAP values to explain the model predictions and identify which molecular substructures are most important for the classification.

## Dataset
The data is fetched directly from ChEMBL using their web resource client. The target variable is the ATC Level 1 category. Classes with fewer than 5 samples are removed to allow for stratified data splitting. The dataset is highly imbalanced with Class N Nervous system being the largest class.

## Methodology
The dataset is split into an 80 percent training set and a 20 percent testing set using stratified sampling. We train and compare five different models which are Random Forest, XGBoost, Logistic Regression, Multi Layer Perceptron (MLP), and Support Vector Machine (SVM). Class weights are balanced where applicable to handle the dataset imbalance.

## Explainability SHAP
To ensure the model is learning relevant chemical substructures we applied SHAP SHapley Additive exPlanations using TreeExplainer on the best performing model. The SHAP summary plot shows the top molecular features that have the highest average impact on the model output magnitude for predicting the ATC classes.

## Future Work
Future work could include utilizing Graph Neural Networks GNNs to learn directly from the molecular graphs which often outperform traditional fingerprinting methods in cheminformatics.