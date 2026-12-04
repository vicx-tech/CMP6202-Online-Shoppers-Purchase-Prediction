# Predicting Online Customer Purchasing Intention

## Project Overview

This project investigates the application of supervised machine learning to predict whether an online shopping session will result in a purchase. The study compares different classification algorithms to identify their effectiveness in predicting customer purchasing behaviour.

## Academic Information

- Author: Victor-Fubara Dadie Eretoru
- Institution: Birmingham City University
- Module: CMP6202
- Academic Year: 2026/2027

## Dataset

Online Shoppers Purchasing Intention Dataset.

Source: UCI Machine Learning Repository

https://doi.org/10.24432/C5F88Q

- Original dataset: 12,330 observations
- Total columns: 18
- Experimental sample: 5,000 observations
- Training dataset: 4,000 observations
- Testing dataset: 1,000 observations
- Target variable: Revenue
- Dataset licence: CC BY 4.0

## Machine Learning Algorithms

- Dummy Classifier
- Logistic Regression
- Random Forest
- Gradient Boosting

## Methodology

- Exploratory data analysis
- Missing value and duplicate investigation
- Data cleaning and preprocessing
- Categorical feature encoding
- Stratified train-test splitting
- Five-fold cross-validation
- Hyperparameter tuning
- Model training and evaluation
- Performance comparison
- Feature importance analysis

## Experimental Results

Random Forest was selected based on cross-validation performance.

The tuned Random Forest achieved the following test results:

| Evaluation Metric | Result |
|---|---:|
| Accuracy | 69.00% |
| Precision | 25.94% |
| Recall | 53.21% |
| F1 Score | 0.3487 |
| ROC-AUC | 0.7312 |

## Technologies and Libraries

- Python
- Pandas
- NumPy
- Scikit-learn
- Matplotlib
- Google Colab
- UCI Machine Learning Repository

## Repository Contents

- analysis.py: Main Python implementation.
- CMP6202_Implementation.ipynb: Google Colab implementation notebook.
- online_shoppers_intention.csv: Original dataset.
- requirements.txt: Required Python dependencies.
- Results folder: Experimental results, confusion matrices, feature importance, correlation heatmaps and model comparison graphs.

## Installation

Install the required Python libraries using:

```bash
pip install -r requirements.txt
```

## How to Run the Project

Download or clone this repository.

Ensure the dataset and analysis.py are located in the same directory.

Execute the Python script using:

```bash
python analysis.py
```

The script generates experimental results and visualisations in the results folder.

Alternatively, open the implementation notebook in Google Colab and follow the notebook execution steps.

## Professional Development

The following Kaggle Learn courses were completed on 3 December 2026 to support professional and technical development:

- Intro to Machine Learning
- Intermediate Machine Learning
- Pandas
- Data Visualization

These courses supported the development of skills in data preprocessing, model training, cross-validation, hyperparameter tuning and data visualisation.

## Acknowledgements

The dataset was provided by Sakar and Kastro (2018) through the UCI Machine Learning Repository.

Generative AI assisted with code development, troubleshooting, documentation and interpretation of results, as declared in the accompanying academic report.

## References

Sakar, C. O., & Kastro, Y. (2018). Online Shoppers Purchasing Intention Dataset. UCI Machine Learning Repository.

https://doi.org/10.24432/C5F88Q
