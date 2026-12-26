# 🩺 Early Detection and Severity Analysis of Lifestyle Diseases Using Stacked Ensemble Learning

### Machine Learning | Healthcare Analytics | Predictive Modeling

## 📌 Project Overview

This project focuses on the early detection and risk analysis of lifestyle-related diseases using Machine Learning techniques.

It uses a Stacked Ensemble Learning approach that combines multiple machine learning algorithms to analyze health-related attributes and generate risk predictions.

Unlike traditional binary classification systems, this project aims to provide more informative outputs through risk categories such as Low, Medium and High, along with risk percentages and preventive suggestions.

## 🎯 Objectives

- Develop a machine learning-based disease risk prediction system.
- Identify potential health risks using patient health attributes.
- Apply ensemble learning to improve predictive performance.
- Generate understandable risk-level predictions.
- Provide suggestions and precautions to encourage early health awareness.

## ✨ Key Features

- **Data Preprocessing:** Prepare and clean the dataset for model training.
- **Feature Scaling:** Apply StandardScaler to numerical features.
- **Multiple ML Models:** Use Logistic Regression, Decision Tree and Random Forest.
- **Stacking Ensemble:** Combine multiple base models into an ensemble classifier.
- **Risk Analysis:** Generate Low, Medium and High risk categories.
- **Risk Percentage:** Present prediction results in an understandable format.
- **Preventive Suggestions:** Provide precautionary suggestions based on the prediction output.

## 🧠 Machine Learning Algorithms

The project uses the following machine learning models:

1. Logistic Regression
2. Decision Tree Classifier
3. Random Forest Classifier

These models are combined using a Stacking Classifier to leverage their individual predictive capabilities.

## 🏗️ Project Workflow

```text
       Cleveland Heart Disease Dataset
                    |
                    v
            Data Preprocessing
                    |
                    v
             Feature Scaling
             (StandardScaler)
                    |
                    v
             Train-Test Split
                 (80:20)
                    |
                    v
           Base Machine Learning Models
             /        |        \
            v         v         v
       Logistic    Decision   Random
      Regression    Tree      Forest
             \        |        /
                    |
                    v
             Stacking Classifier
                    |
                    v
             Risk Prediction
                    |
                    v
          Low / Medium / High Risk
                    |
                    v
          Suggestions and Precautions
```

## 📊 Dataset

**Dataset:** Cleveland Heart Disease Dataset

The dataset contains health-related attributes used to develop and evaluate the machine learning model.

The data is used for preprocessing, feature scaling, model training and performance evaluation.

## 🛠️ Technology Stack

- **Programming Language:** Python
- **Machine Learning:** Scikit-learn
- **Data Processing:** Pandas, NumPy
- **Feature Scaling:** StandardScaler
- **Visualization:** Matplotlib, Seaborn
- **Development Environment:** Google Colab

## 📈 Model Performance

The project achieved approximately **88% accuracy** in the reported model evaluation.

| Parameter | Details |
|---|---|
| Dataset | Cleveland Heart Disease |
| Train-Test Split | 80:20 |
| Feature Scaling | StandardScaler |
| Ensemble Technique | Stacking Classifier |
| Base Models | Logistic Regression, Decision Tree, Random Forest |
| Reported Accuracy | Approximately 88% |

*Results are based on the project's reported evaluation. Model performance may vary with data splitting and validation methods.*

## 🚀 How to Run the Project

### 1. Clone the Repository

```bash
git clone YOUR_REPOSITORY_URL
```

### 2. Navigate to the Project Folder

```bash
cd YOUR_REPOSITORY_NAME
```

### 3. Install Required Libraries

```bash
pip install pandas numpy scikit-learn matplotlib seaborn
```

### 4. Run the Project

Open the project notebook in Google Colab or Jupyter Notebook and execute the cells in sequence.

## 📸 Project Screenshots

Screenshots of the following project components can be added here:

- Dataset preprocessing
- Model training
- Model evaluation
- Risk prediction results
- Output and precautionary suggestions

## 🔮 Future Enhancements

- Integration of additional health datasets.
- Improved model validation and evaluation.
- Enhanced visualization of risk predictions.
- Development of a user-friendly web application.
- Integration of explainable AI techniques.

## ⚠️ Disclaimer

This project is developed for educational and research purposes. Its predictions are not a substitute for professional medical diagnosis or advice.

## 👩‍💻 Developer

**Harshita Singh**

B.Tech – Computer Science and Engineering (Artificial Intelligence)

Noida Institute of Engineering and Technology

[GitHub Profile](https://github.com/Harshita-singh2020)

---

⭐ If you find this project interesting, feel free to explore the repository!
