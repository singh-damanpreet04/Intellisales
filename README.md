# IntelliSales - AI-Powered Sales Analysis & Forecasting

## Overview
IntelliSales is a comprehensive data science project that performs sales analysis, trend identification, and forecasting using Machine Learning and AI technologies. The system handles multiple dataset formats and provides natural language insights.

## Key Features
- **Multi-format Data Ingestion**: Handle various dataset structures (Date-based, Seasonal, Price/Quantity)
- **Automated EDA**: Exploratory Data Analysis with interactive visualizations
- **Ensemble ML Models**: XGBoost, Random Forest, Linear Regression, LSTM
- **Time Series Forecasting**: Multi-horizon predictions with confidence intervals
- **AI-Powered Insights**: Natural Language Generation for business reports
- **Interactive Dashboard**: Streamlit-based user interface

## Project Structure
```
IntelliSales/
├── data/                   # Sample datasets
├── src/
│   ├── data_processing/    # Data ingestion & preprocessing
│   ├── eda/               # Exploratory Data Analysis
│   ├── models/            # ML models and ensemble
│   ├── forecasting/       # Time series forecasting
│   ├── nlg/               # Natural Language Generation
│   └── utils/             # Utility functions
├── streamlit_app/          # Streamlit dashboard
├── notebooks/             # Jupyter notebooks for analysis
├── tests/                 # Unit tests
├── requirements.txt       # Python dependencies
└── README.md              # Project documentation
```

## Installation

1. Create virtual environment:
```bash
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
```

2. Install dependencies:
```bash
pip install -r requirements.txt
```

3. Run the application:
```bash
streamlit run streamlit_app/app.py
```

## Usage

1. Upload your sales dataset (CSV, Excel)
2. The system automatically detects dataset type and preprocesses data
3. View EDA results and visualizations
4. Train multiple ML models with ensemble selection
5. Generate forecasts and natural language insights
6. Export reports and findings

## Dataset Support

The system handles multiple dataset formats:
- **Type 1**: Sales + Date columns
- **Type 2**: Sales + Season columns  
- **Type 3**: Price + Quantity (calculates Sales)

## Technologies Used

- **Backend**: Python, FastAPI
- **ML**: scikit-learn, XGBoost, TensorFlow
- **Frontend**: Streamlit
- **Visualization**: Plotly, Seaborn
- **NLG**: Transformers, OpenAI API

## Authors
Industrial Training Project - Data Science with AI
