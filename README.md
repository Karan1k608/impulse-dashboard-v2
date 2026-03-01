# 💳 Financial Impulse Behaviour Intelligence System

AI-powered behavioral analytics system designed to predict:

- 🎯 Impulse Risk Score (0–100)
- 📊 Spending Risk Level (Low / Moderate / High)
- 🔍 Behavioural Trigger Patterns
- 💡 Personalized Financial Recommendations

---

## 🚀 Key Highlights

- Behavioral finance-driven predictive modeling
- Random Forest ensemble learning
- Probability-to-risk score calibration engine
- Feature importance analysis for interpretability
- Interactive dashboard using Flask + Chart.js
- Real-time impulse risk simulation

---

## 📌 Problem Statement

Young adults frequently make emotionally driven financial decisions influenced by:

- Late-night vulnerability
- Weekend relaxation bias
- Liquidity stress
- High transaction-to-income imbalance
- End-of-month financial pressure

Traditional budgeting applications are reactive — they track past expenses but fail to detect upcoming impulsive behavior.

👉 This project predicts early impulse risk signals using structured financial and behavioral indicators, enabling proactive intervention before risky spending occurs.

---

## 📊 Dataset & Features

The dataset simulates structured financial behavior patterns.

📁 Dataset file: `synthetic_impulse_data.csv`

### 📌 Dataset Characteristics

- 20,000 records
- Age group: 18–35
- Target variable: `impulse`
  - 0 = Controlled transaction
  - 1 = Impulsive transaction

---

### 💰 Financial Features

- Monthly Income
- Average Monthly Spend
- Transaction Amount
- Balance Remaining

---

### ⏰ Behavioral & Temporal Features

- Late-Night Transaction (0/1)
- Weekend Purchase (0/1)
- Gap Between Transactions (minutes)
- Day of Month

---

### 🛍 Transaction Context

- Category (Shopping, Entertainment, Travel, Food, Bills, Groceries)

---

## 🔄 Data Generation (Simulation)

Since real labeled impulse datasets are unavailable, synthetic data was generated using `generate_data.py`.

Embedded behavioral logic:

- High transaction-to-income ratio → higher impulse probability
- Low balance-to-income ratio → liquidity stress
- Late-night transactions → emotional vulnerability
- End-of-month purchases → financial pressure bias
- Random noise added to simulate real-world variability

👉 This ensures meaningful behavioral learning while maintaining realistic data variability.

---

## ⚙️ Approach & Methodology

1️⃣ Data Preprocessing  
- One-hot encoding of category  
- Structured numerical formatting  

2️⃣ Feature Engineering  
- Behavioral ratio extraction  
- Temporal signal encoding  
- Financial stress indicators  

3️⃣ Model Training  
- Random Forest Classifier  
- Balanced class weights  
- Ensemble learning for non-linear behavioral patterns  

4️⃣ Risk Score Calibration  
- Probability transformed using logistic smoothing  
- Converted into 0–100 Impulse Risk Score  

5️⃣ Behaviour Profiling Logic  
- Rule-based interpretation of behavioral triggers  

6️⃣ Visualization  
- Flask backend API  
- Chart.js for performance and feature importance visualization  

---

## 🏗️ System Architecture

User Input (Income, Amount, Timing, etc.)  
        ↓  
Feature Engineering Layer  
        ↓  
Random Forest Model  
        ↓  
Probability Output  
        ↓  
Risk Score Engine (0–100 Scaling)  
        ↓  
Behaviour Profiling Logic  
        ↓  
Recommendation Engine  
        ↓  
Dashboard Visualization  

---

## 🤖 Model Used

### 🌳 Random Forest Classifier

Chosen because:

- Captures complex non-linear behavioral relationships
- Performs strongly on structured tabular data
- Handles feature interactions effectively
- Reduces overfitting through ensemble learning
- Provides feature importance for interpretability

---

## 📈 Evaluation Metrics

Model evaluated using an 80–20 stratified split.

- Accuracy: 0.68
- Precision: 0.58
- Recall: 0.60
- F1 Score: 0.59
- ROC-AUC: 0.74

👉 ROC-AUC of 0.74 demonstrates meaningful discrimination between controlled and impulsive transactions.

Performance reflects realistic behavioral complexity rather than artificial overfitting.

---

## 🧠 Behavioural Insights

- Late-night transactions significantly increase impulse risk
- High transaction-to-income ratio strongly predicts impulsivity
- Low liquidity amplifies emotional spending behavior
- End-of-month purchases correlate with stress-driven decisions
- Weekend transactions show elevated emotional bias

Key Insight:

Financial impulsivity is situational and emotionally influenced rather than purely income-driven.

---

## 💡 Output Explanation

The dashboard provides:

- 🎯 Impulse Risk Score (0–100)
- 📊 Risk Classification (Low / Moderate / High)
- 🔍 Behaviour Profile Identification
- ⚠ Trigger Detection
- 💡 Personalized Financial Recommendations
- 📈 Feature Importance Visualization
- 📊 Model Performance Metrics Overview

The system transforms predictive probability into actionable behavioral intelligence.

---

## 📦 Requirements

Install dependencies:

pip install -r requirements.txt

If `requirements.txt` is unavailable:

pip install flask pandas numpy scikit-learn

---

## ▶️ How to Run

1️⃣ Clone the repository:

git clone https://github.com/Karan1k608/impulse-dashboard-v2.git  
cd impulse-dashboard-v2  

2️⃣ Create virtual environment:

python3 -m venv venv  
source venv/bin/activate  

3️⃣ Generate dataset:

python generate_data.py  

4️⃣ Train model:

python train_model.py  

5️⃣ Run application:

python app.py  

6️⃣ Open in browser:

http://127.0.0.1:5000  

---

## 📊 Output Dashboard

The dashboard displays:

- Animated impulse risk score
- Dynamic risk progress bar
- Behavioural trigger list
- Personalized recommendation
- Feature importance chart
- Model metrics visualization

---

## 🌍 Practical Impact

- Digital banking behavioral monitoring
- BNPL impulse risk detection
- Credit card transaction intelligence
- Youth financial wellness platforms
- Behaviour-aware budgeting systems

---

## 🔮 Future Scope

- Real-time banking API integration
- Sequential behavior modeling (LSTM / Transformer)
- Longitudinal user behavior tracking
- Reinforcement learning-based adaptive nudges
- Emotion-aware transaction modeling

---

## 👨‍💻 Author

Karan K  
Integrated M.Tech CSE (Business Analytics)  
VIT Chennai
