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
**Dataset property --> Value:**
Total observations --> 569,
Input features --> 30,
Classification classes --> 2 (malignant and benign),
Training set --> 455 observations (80%),
Testing set --> 114 observations (20%),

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

**RESULTS:**
The following values were taken from the completed program run shown in the project terminal. The test set 
contained 114 samples: 42 malignant and 72 benign. 
<img width="527" height="386" alt="image" src="https://github.com/user-attachments/assets/f505230b-1fe0-46c5-a12e-5aaa7880228b" />

**LIMITATIONS:**
• The dataset is a benchmark dataset and does not represent every patient population or clinical setting. 
• Performance is measured on one held-out test split; cross-validation and external validation would provide 
stronger evidence. 
• Feature-importance scores from Random Forest can be biased and do not establish biological or causal 
importance. 
• A false-negative malignant prediction is a serious error; recall and error patterns must be examined, not 
accuracy alone. 
• This program is for educational purposes and must not be used to diagnose patients or guide treatment.

**CONCLUSION:**
The project successfully demonstrates a complete supervised machine-learning workflow using Random Forest 
classification. The dataset was divided into training and testing subsets, 10 features were selected within a pipeline, 
and the model was evaluated on 114 unseen test observations. The recorded test run achieved 95.61% accuracy 
and 98.81% ROC-AUC. The project also generated prediction files and visualizations that support interpretation of 
model performance. Further validation would be required before any real-world medical application.

**REFERENCES:**
1. Wolberg, W. H., Street, W. N., and Mangasarian, O. L. Breast Cancer Wisconsin (Diagnostic) Data Set. UCI 
Machine Learning Repository. 
2. Pedregosa, F., et al. (2011). Scikit-learn: Machine Learning in Python. Journal of Machine Learning Research, 12, 
2825–2830. 
3. Breiman, L. (2001). Random Forests. Machine Learning, 45, 5–32.
4. Scikit-learn Developers. Scikit-learn documentation: RandomForestClassifier, SelectKBest, model selection and 
classification metrics. 
5. Hunter, J. D. (2007). Matplotlib: A 2D Graphics Environment. Computing in Science & Engineering, 9(3), 90–95.





