# Sales Prediction Using Python

## Project Overview

This project aims to predict product sales based on advertising expenditures across different marketing channels such as TV, Radio, and Newspaper. Using Machine Learning techniques, businesses can estimate future sales and optimize their marketing budgets.

---

## Objective

- Analyze advertising data.
- Understand the relationship between advertising spend and sales.
- Build a predictive model using Linear Regression.
- Evaluate model performance using regression metrics.
- Generate insights for business decision-making.

---

## Technologies Used

- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-Learn
- Jupyter Notebook

---

## Dataset

The dataset contains the following features:

| Feature | Description |
|----------|------------|
| TV | Advertising budget spent on TV |
| Radio | Advertising budget spent on Radio |
| Newspaper | Advertising budget spent on Newspaper |
| Sales | Product sales generated |

---

## Project Workflow

### 1. Data Collection
Load the advertising dataset into Python.

### 2. Data Cleaning
- Check missing values
- Remove null values
- Save cleaned dataset

### 3. Exploratory Data Analysis (EDA)
- Sales Distribution
- Correlation Analysis
- TV vs Sales
- Radio vs Sales
- Newspaper vs Sales

### 4. Model Building
- Split dataset into training and testing sets
- Train Linear Regression model

### 5. Model Evaluation
- Mean Absolute Error (MAE)
- Mean Squared Error (MSE)
- R² Score

### 6. Visualization
Generate visualizations to understand trends and model performance.

---

## Visualizations Generated

- Sales Distribution
- Correlation Heatmap
- TV vs Sales
- Radio vs Sales
- Newspaper vs Sales
- Actual vs Predicted Sales
- Feature Importance

---

## Results

The Linear Regression model successfully predicts sales based on advertising expenditure.

### Key Findings

- TV advertising has the highest impact on sales.
- Radio advertising also contributes significantly.
- Newspaper advertising has a relatively lower effect.
- Advertising budget allocation directly influences sales performance.

---

## How to Run

### Install Required Libraries

```bash
pip install -r requirements.txt
```

### Run the Project

```bash
python Sales_Prediction.py
```

or

```bash
jupyter notebook sales_prediction.ipynb
```

---

## Folder Structure

CodeAlpha_Sales_Prediction/

├── advertising.csv

├── Cleaned_Data.csv

├── sales_prediction.ipynb

├── Sales_Prediction.py

├── README.md

├── requirements.txt

└── images/

├── sales_distribution.png

├── correlation_heatmap.png

├── tv_vs_sales.png

├── radio_vs_sales.png

├── newspaper_vs_sales.png

├── actual_vs_predicted.png

└── feature_importance.png

---

## Conclusion

This project demonstrates how Machine Learning can be used to forecast sales based on advertising investments. The insights generated can help businesses optimize marketing strategies and improve revenue generation.