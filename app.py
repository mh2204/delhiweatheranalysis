import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
import os

# Set page configuration
st.set_page_config(page_title="Delhi Weather & AQI Analysis", layout="wide")

# Load data
@st.cache_data
def load_data():
    if os.path.exists('delhi_air_quality.csv'):
        df = pd.read_csv('delhi_air_quality.csv')
        df['event_timestamp'] = pd.to_datetime(df['event_timestamp'], errors='coerce')
        return df
    return None

# Load model
@st.cache_resource
def load_model():
    if os.path.exists('models/aqi_model.pkl'):
        return joblib.load('models/aqi_model.pkl')
    return None

df = load_data()
model = load_model()

# Sidebar
st.sidebar.title("Navigation")
page = st.sidebar.radio("Go to", ["Project Overview", "Data Analysis (EDA)", "Predict AQI"])

if page == "Project Overview":
    st.title("Delhi Weather & Air Quality Analysis")
    st.markdown("""
    This project analyzes weather and air quality data from Delhi to understand pollution trends and predict AQI levels.
    
    ### Key Features:
    - **Data Analysis**: Explore historical weather patterns and their impact on air quality.
    - **Predictive Modeling**: Use machine learning to forecast AQI based on current weather conditions.
    """)
    
    if df is not None:
        st.subheader("Dataset Preview")
        st.dataframe(df.head())
        
        st.subheader("Dataset Statistics")
        st.write(df.describe())
    else:
        st.warning("Data not found. Please run analysis.py first to download and process data.")

elif page == "Data Analysis (EDA)":
    st.title("Exploratory Data Analysis")
    
    if df is not None:
        st.subheader("Correlation Heatmap")
        fig, ax = plt.subplots(figsize=(10, 8))
        # Select numeric columns only
        numeric_df = df.select_dtypes(include=[np.number])
        sns.heatmap(numeric_df.corr(), annot=True, cmap='coolwarm', fmt=".2f", ax=ax)
        st.pyplot(fig)
        
        st.subheader("AQI Trends Over Time")
        if 'event_timestamp' in df.columns:
            # Resample by month for cleaner plot
            df_monthly = df.resample('M', on='event_timestamp').mean(numeric_only=True)
            
            fig2, ax2 = plt.subplots(figsize=(12, 6))
            ax2.plot(df_monthly.index, df_monthly['aqi'], label='AQI', color='red')
            ax2.set_title("Monthly Average AQI")
            ax2.set_ylabel("AQI")
            ax2.set_xlabel("Date")
            st.pyplot(fig2)
        
        st.subheader("AQI vs Temperature")
        fig3, ax3 = plt.subplots(figsize=(10, 6))
        sns.scatterplot(x='temperature', y='aqi', data=df, alpha=0.5, ax=ax3)
        st.pyplot(fig3)
        
    else:
        st.warning("Data not found.")

elif page == "Predict AQI":
    st.title("Predict Air Quality Index (AQI)")
    
    if model is not None:
        st.subheader("Enter Weather Conditions")
        
        col1, col2 = st.columns(2)
        
        with col1:
            temperature = st.number_input("Temperature (°C)", min_value=0.0, max_value=50.0, value=25.0)
            humidity = st.number_input("Humidity (%)", min_value=0.0, max_value=100.0, value=50.0)
            wind_speed = st.number_input("Wind Speed (km/h)", min_value=0.0, max_value=100.0, value=10.0)
            pm25 = st.number_input("PM2.5", min_value=0.0, max_value=1000.0, value=100.0)
        
        with col2:
            pm10 = st.number_input("PM10", min_value=0.0, max_value=1000.0, value=200.0)
            no2 = st.number_input("NO2", min_value=0.0, max_value=500.0, value=40.0)
            so2 = st.number_input("SO2", min_value=0.0, max_value=500.0, value=10.0)
            o3 = st.number_input("Ozone (O3)", min_value=0.0, max_value=500.0, value=50.0)
            co = st.number_input("CO", min_value=0.0, max_value=100.0, value=1.0)
        
        if st.button("Predict AQI"):
            input_data = pd.DataFrame([[temperature, humidity, wind_speed, pm25, pm10, no2, so2, o3, co]],
                                      columns=['temperature', 'humidity', 'wind_speed', 'pm25', 'pm10', 'no2', 'so2', 'o3', 'co'])
            prediction = model.predict(input_data)[0]
            
            st.success(f"Predicted AQI: {prediction:.2f}")
            
            if prediction <= 50:
                st.markdown("**Air Quality:** Good 🟢")
            elif prediction <= 100:
                st.markdown("**Air Quality:** Satisfactory 🟡")
            elif prediction <= 200:
                st.markdown("**Air Quality:** Moderate 🟠")
            elif prediction <= 300:
                st.markdown("**Air Quality:** Poor 🔴")
            elif prediction <= 400:
                st.markdown("**Air Quality:** Very Poor 🟣")
            else:
                st.markdown("**Air Quality:** Severe 🟤")
            
    else:
        st.error("Model not found. Please ensure 'models/aqi_model.pkl' exists.")
