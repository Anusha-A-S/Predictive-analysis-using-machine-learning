# Predictive-analysis-using-machine-learning
Breast Cancer Classification Using Random Forest 
COMPANY: CODTECH IT SOLUTIONS

NAME: ANUSHA ASHOK SANNINGAPPANAVAR

INTERN ID: CITS7383

DOMAIN: DATA ANALYTICS

DURATION: 8 WEEKS

MENTOR: NEELA SANTOSH

**ABSTRACT:**
This project demonstrates predictive analysis using a supervised machine-learning classification algorithm. The 
Breast Cancer Wisconsin Diagnostic dataset was used to classify tumour samples as malignant or benign. The 
workflow included dataset loading, train-test splitting, feature selection, Random Forest model training, and 
evaluation using classification metrics and visualizations. On the recorded test run, the model achieved 95.61% 
accuracy and a ROC-AUC score of 98.81%. 

**OBJECTIVES:** 
• Load and explore a labelled biological dataset. 
• Select informative input features before model training. 
• Train a Random Forest Classifier for binary classification. 
• Evaluate model predictions using standard classification metrics. 
• Generate a confusion matrix, ROC curve and feature-importance plot.

**DATASET DESCRIPTION:**
The project uses the Breast Cancer Wisconsin Diagnostic dataset distributed with scikit-learn. It contains 569 
observations and 30 numerical input features. The features describe characteristics of cell nuclei, including radius, 
texture, perimeter, area, smoothness, compactness and related measurements. The target contains two classes: 
malignant (0) and benign (1).
**Dataset property --> Value**
Total observations --> 569 
Input features --> 30
Classification classes --> 2 (malignant and benign) 
Training set --> 455 observations (80%) 
Testing set --> 114 observations (20%)

**METHODOLOGY:**
1) Dataset loading: The load_breast_cancer() function from scikit-learn loads the dataset. The input measurements 
are stored as X and the class labels as y. 
2) Train-test splitting: The data is divided into 80% training data and 20% testing data. Stratification preserves the 
class proportions in both subsets. random_state=42 makes the split reproducible. 
3) Feature selection: SelectKBest with the f_classif scoring function selects the 10 features with the strongest 
univariate association with the class label. It is placed inside a pipeline so selection is fitted using training data only. 
4) Model training: Random forest classifier combines predictions from 200 decision trees. random_state=42 supports 
reproducibility, class_weight='balanced' adjusts class weights, and n_jobs=-1 uses available CPU cores. 
5) Prediction: The trained pipeline predicts the class of each test observation and estimates the probability for the 
benign class. 
6) Evaluation: Accuracy, malignant-class precision, malignant-class recall, malignant-class F1-score and ROC-AUC are 
calculated. A classification report and plots are also saved.

RESULTS:
The following values were taken from the completed program run shown in the project terminal. The test set 
contained 114 samples: 42 malignant and 72 benign. 
<img width="527" height="386" alt="image" src="https://github.com/user-attachments/assets/f505230b-1fe0-46c5-a12e-5aaa7880228b" />








