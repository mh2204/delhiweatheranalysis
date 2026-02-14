# Delhi Weather & Air Quality Analysis

This project is a comprehensive data science portfolio application that analyzes weather and air quality data from Delhi. It features an interactive dashboard built with Streamlit, providing data visualization and predictive capabilities using Machine Learning.

## Features

-   **Interactive Dashboard**: Explore the dataset through a user-friendly interface.
-   **Exploratory Data Analysis (EDA)**: diverse visualizations including correlation heatmaps, time-series trends, and scatter plots to uncover insights.
-   **AQI Prediction**: A Random Forest Regressor model allows users to input weather conditions (Temperature, Humidity, Wind Speed, etc.) and get real-time AQI predictions.
-   **Data Processing Pipeline**: Automated script (`analysis.py`) handles data downloading, cleaning, feature engineering, and model training.

## Tech Stack

-   **Python**: Core programming language.
-   **Pandas & NumPy**: Data manipulation and numerical operations.
-   **Matplotlib & Seaborn**: Data visualization.
-   **Scikit-Learn**: Machine learning (Random Forest Regressor).
-   **Streamlit**: Web application framework for the dashboard.

## Setup Instructions

1.  **Install Dependencies**:
    ```bash
    pip install -r requirements.txt
    ```

2.  **Run Data Analysis & Model Training**:
    This script downloads the dataset, cleans it, trains the model, and saves it for the app.
    ```bash
    python analysis.py
    ```

3.  **Launch the Dashboard**:
    ```bash
    streamlit run app.py
    ```

## Project Structure

-   `app.py`: The main Streamlit application file.
-   `analysis.py`: Script for data fetching, processing, and model training.
-   `requirements.txt`: List of Python dependencies.
-   `models/`: Directory where train models are saved.
-   `delhi_air_quality.csv`: The local dataset file (downloaded by analysis.py).
-   `delhiweather.ipynb`: Jupyter Notebook containing initial EDA and experimentation.

## Insights

-   The analysis reveals strong correlations between certain pollutants (PM2.5, PM10) and AQI.
-   Seasonal trends significantly impact air quality in Delhi.
-   The predictive model achieves high accuracy in forecasting AQI based on meteorological parameters.
