# BIA Assignment 8 – Supervised Learning Classification: Titanic Survival Prediction

- **Student:** Meryulis Zambrano
- **Program:** Diploma in Business Intelligence Analyst (BIA) – Willis College
- **Course:** Introduction to AI – Lesson 8: Supervised Learning – Classification

## Project description
This project predicts whether a Titanic passenger survived (1) or not (0), a binary classification problem. It covers data preprocessing, exploratory data analysis (EDA), training and evaluation of four classification models, model interpretation, and a deployment and monitoring proposal.

## Dataset
- **Titanic dataset** (public, available on Kaggle and in the Seaborn library): 891 passengers, 15 columns.
- The notebook loads it with `sns.load_dataset('titanic')` and also saves a copy as `titanic.csv` (included in this repository).

## Steps
1. **Preprocessing:** removed 107 duplicated rows, removed redundant/leakage columns, filled missing values (age → median, embarked → mode), encoded categorical data (Label Encoding for `sex`, One-Hot Encoding for `embarked`), scaled with `StandardScaler`, and made a stratified 75/25 train/test split.
2. **EDA:** class distribution, feature distributions, survival by sex/class/fare, age by survival, and a correlation heatmap.
3. **Models:** Logistic Regression, K-Nearest Neighbors (k = 11), Decision Tree, Random Forest, plus 5-fold cross-validation.
4. **Evaluation:** accuracy, precision, recall, F1-score, ROC-AUC, classification reports, confusion matrices, ROC curves and feature importance.
5. **Deployment:** the best model and the scaler are saved with `joblib`, loaded again, and used to predict a new passenger.

## Results (test data)
| Model | Accuracy | Precision | Recall | F1-score | ROC-AUC |
|---|---|---|---|---|---|
| **KNN (k = 11)** | **0.847** | 0.849 | 0.765 | **0.805** | **0.897** |
| Random Forest | 0.842 | 0.879 | 0.716 | 0.789 | 0.895 |
| Logistic Regression | 0.816 | 0.778 | 0.778 | 0.778 | 0.889 |
| Decision Tree | 0.796 | 0.873 | 0.593 | 0.706 | 0.836 |

**Best model:** KNN (k = 11).

## How to set up and run the notebook
**Option 1 – Google Colab (recommended)**
1. Open [Google Colab](https://colab.research.google.com/) and select **File → Open notebook → GitHub**.
2. Paste this repository URL and open `Assignment_8_Supervised_Learning_Classification_Meryulis.ipynb`.
3. Select **Runtime → Run all**. All the libraries are already installed in Colab, and the dataset is loaded from Seaborn, so you do not need to upload anything.

**Option 2 – Jupyter Notebook (local)**
1. Install Python 3 and the libraries:
   ```
   pip install numpy pandas matplotlib seaborn scikit-learn joblib jupyter
   ```
2. Clone the repository:
   ```
   git clone https://github.com/meryuliszambrano-prog/BIA-Supervised-Learning-Classification-titanic.git
   ```
3. Run `jupyter notebook`, open the `.ipynb` file and run all the cells.

## Files
- `Assignment_8_Supervised_Learning_Classification_Meryulis.ipynb`: notebook with code and outputs
- `Assignment_8_Report.pdf`: two-page report
- `Assignment_8_Supervised_Learning_Classification_Meryulis.pdf`: notebook exported to PDF
- `titanic.csv`: dataset
- `README.md`: this file

## Tools
Python, pandas, NumPy, Matplotlib, Seaborn, scikit-learn, joblib – Google Colab / Jupyter.
