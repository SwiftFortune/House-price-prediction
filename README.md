# 🏠 House Price Prediction using Machine Learning

## 📘 Project Overview

This project aims to predict **house prices** based on various features such as area, number of bedrooms, bathrooms, presence of main roads, furnishing status, and more. The goal is to help understand the key factors that influence housing prices and build a reliable regression model to make price predictions.

---

## 🎯 Problem Statement

House prices are influenced by several numerical and categorical factors. The task is to analyze the data, remove outliers, encode categorical features, and train multiple regression models to accurately predict house prices.

---

## 📊 Dataset

The dataset used in this project is `Housing.csv`.

### **Key Features**

| Feature            | Description                                               |
| ------------------ | --------------------------------------------------------- |
| `price`            | Price of the house (target variable)                      |
| `area`             | Total area of the house                                   |
| `bedrooms`         | Number of bedrooms                                        |
| `bathrooms`        | Number of bathrooms                                       |
| `stories`          | Number of stories                                         |
| `mainroad`         | Whether house is connected to a main road                 |
| `guestroom`        | Availability of guest room                                |
| `basement`         | Availability of basement                                  |
| `hotwaterheating`  | Hot water heating availability                            |
| `airconditioning`  | Air conditioning availability                             |
| `parking`          | Number of parking spaces                                  |
| `prefarea`         | Preferred area or not                                     |
| `furnishingstatus` | Type of furnishing (furnished/semi-furnished/unfurnished) |

---

## 🧹 Data Preprocessing Steps

1. **Loaded the dataset** using Pandas.
2. **Exploratory Data Analysis (EDA)**:

   * Checked data types, summary statistics, and null values.
   * Visualized outliers using Seaborn boxplots.
3. **Outlier Removal**:

   * Applied IQR (Interquartile Range) method to remove extreme values in `price`.
4. **Label Encoding**:

   * Converted categorical variables (`mainroad`, `guestroom`, etc.) into numeric format using `LabelEncoder`.
5. **Feature Scaling**:

   * Standardized the dataset using `StandardScaler` for uniform feature range.

---

## 🧠 Model Building

Trained multiple regression models to compare performance:

| Model                       | R² Score | Description                                      |
| --------------------------- | -------- | ------------------------------------------------ |
| **Linear Regression**       | ~82–85%  | Baseline model                                   |
| **Ridge Regression**        | ~84%     | Handles multicollinearity                        |
| **Lasso Regression**        | ~83%     | Performs feature selection                       |
| **Random Forest Regressor** | ~90%+    | Best performing model (non-linear relationships) |

---

## 📈 Evaluation Metrics

Models were evaluated using:

* **R² Score** — Goodness of fit
* **MAE (Mean Absolute Error)**
* **MSE (Mean Squared Error)**
* **RMSE (Root Mean Squared Error)**

Example output:

```
📊 Model Evaluation Metrics:
✅ R2 Score       : 90.45%
📉 MAE (Error)    : 200000.35
📉 MSE            : 6.8e+10
📉 RMSE           : 260507.12
```

---

## 💾 Model Saving

The best-performing model (`Linear Regression`) was saved using `joblib`:

```python
import joblib
joblib.dump(lr, 'house_price_model.pkl')
```

This model can later be used for deployment or integration in a web application.

---

## 📚 Technologies Used

* **Python** 🐍
* **Pandas**, **NumPy** – Data handling
* **Matplotlib**, **Seaborn** – Visualization
* **Scikit-learn** – Machine Learning
* **Joblib** – Model serialization
