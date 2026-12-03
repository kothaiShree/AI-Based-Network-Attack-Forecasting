# AI-Based Network Attack Forecasting

## Overview

AI-Based Network Attack Forecasting is a machine learning project that analyzes network traffic data to identify attack patterns and forecast potential future network attacks.

The project uses machine learning and LSTM-based deep learning models to study network traffic sequences and support early identification of suspicious network activity.

## Objectives

- Analyze network traffic data.
- Identify patterns associated with network attacks.
- Apply machine learning and deep learning techniques.
- Forecast potential future network attack activity.
- Present prediction results through an interactive dashboard.

## Technologies Used

- **Programming Language:** Python
- **Machine Learning:** Scikit-learn
- **Deep Learning:** TensorFlow / Keras
- **Data Processing:** Pandas, NumPy
- **Visualization:** Streamlit
- **Dataset:** CIC-IDS2018

## Project Structure

```text
AI-Based-Network-Attack-Forecasting/
│
├── dashboard/
│   └── app.py
│
├── data/
│   └── y_sequences.npy
│
├── models/
│   ├── future_lstm_forecaster.keras
│   ├── future_scaler.pkl
│   ├── logistic_baseline.pkl
│   ├── logistic_scaler.pkl
│   ├── lstm_forecaster.keras
│   └── scaler.pkl
│
├── src/
│   ├── demo_predict.py
│   ├── find_demo_cases.py
│   ├── make_sequences.py
│   ├── predict.py
│   ├── preprocess.py
│   ├── train_baseline.py
│   ├── train_future_forecaster.py
│   └── train_lstm.py
│
├── .gitignore
└── README.md
```

## Key Features

- Network traffic data preprocessing.
- Sequential data preparation for forecasting.
- Logistic Regression baseline model.
- LSTM-based forecasting models.
- Model prediction scripts.
- Interactive Streamlit dashboard.

## Dataset

The project uses the CIC-IDS2018 network traffic dataset.

The original CSV files and large sequence data files are not included in this repository because of GitHub file size limitations.

Obtain the dataset separately and place the required files in the `data/` directory before running the complete preprocessing and training workflow.

## Installation and Setup

### 1. Clone the repository

```bash
git clone https://github.com/kothaiShree/AI-Based-Network-Attack-Forecasting.git
```

### 2. Navigate to the project directory

```bash
cd AI-Based-Network-Attack-Forecasting
```

### 3. Create a virtual environment

```bash
python -m venv venv
```

### 4. Activate the virtual environment

**Windows:**

```bash
venv\Scripts\activate
```

### 5. Install dependencies

```bash
pip install numpy pandas scikit-learn tensorflow streamlit
```

### 6. Run the dashboard

```bash
streamlit run dashboard/app.py
```

## Future Improvements

- Improve forecasting accuracy.
- Integrate real-time network traffic monitoring.
- Add additional attack classification techniques.
- Improve dashboard visualizations.
- Explore deployment for practical network security monitoring.

## Disclaimer

This project is developed for educational and research purposes. Its predictions should not be treated as a replacement for professional network security systems.

## Author

**Kothai Shree**

GitHub: https://github.com/kothaiShree
