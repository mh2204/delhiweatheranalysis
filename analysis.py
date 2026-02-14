import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, r2_score
import joblib
import os

# Create a directory for models if it doesn't exist
if not os.path.exists('models'):
    os.makedirs('models')

import requests
from io import StringIO

LOCAL_DATA_PATH = "delhi_air_quality.csv"

def load_data():
    """Lengths data from local CSV or downloads it if not present."""
    if os.path.exists(LOCAL_DATA_PATH):
        df = pd.read_csv(LOCAL_DATA_PATH)
    else:
        try:
            # Corrected URL based on hf:// schema breakdown:
            # User: abhinavsarkar
            # Repo: delhi_air_quality_feature_store_processed.csv (repo name ends in .csv)
            # File: delhi_air_quality_feature_store_processed.csv
            url = "https://huggingface.co/datasets/abhinavsarkar/delhi_air_quality_feature_store_processed.csv/resolve/main/delhi_air_quality_feature_store_processed.csv"
            print(f"Downloading from {url}...")
            response = requests.get(url)
            response.raise_for_status()
            
            # Save to file
            with open(LOCAL_DATA_PATH, 'wb') as f:
                f.write(response.content)
            
            df = pd.read_csv(LOCAL_DATA_PATH)
        except Exception as e:
            print(f"Error downloading data: {e}")
            return None
    return df

def clean_data(df):
    """Performs initial data cleaning."""
    # Drop duplicates
    df = df.drop_duplicates()
    
    # parse timestamp
    if 'event_timestamp' in df.columns:
        df['event_timestamp'] = pd.to_datetime(df['event_timestamp'], errors='coerce')
    
    # Handle missing values (simple drop for now as dataset is large enough)
    df = df.dropna()
    
    return df

def feature_engineering(df):
    """Adds time-based features."""
    if 'event_timestamp' in df.columns:
        df['hour'] = df['event_timestamp'].dt.hour
        df['day'] = df['event_timestamp'].dt.day
        df['month'] = df['event_timestamp'].dt.month
        df['year'] = df['event_timestamp'].dt.year
        df['day_of_week'] = df['event_timestamp'].dt.dayofweek
        
        # Simple season mapping
        def get_season(month):
            if 3 <= month <= 5:
                return 'Summer'
            elif 6 <= month <= 9:
                return 'Monsoon'
            elif 10 <= month <= 11:
                return 'Post-Monsoon'
            else:
                return 'Winter'
        
        df['season'] = df['month'].apply(get_season)
    
    return df

def train_model(df):
    """Trains a Random Forest model to predict AQI."""
    # Select features
    features = ['temperature', 'humidity', 'wind_speed', 'pm25', 'pm10', 'no2', 'so2', 'o3', 'co']
    target = 'aqi'
    
    # Ensure all features exist
    available_features = [f for f in features if f in df.columns]
    
    if not available_features:
        print("Not enough features to train model.")
        return None, None, None

    X = df[available_features]
    y = df[target]
    
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    model = RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1)
    model.fit(X_train, y_train)
    
    y_pred = model.predict(X_test)
    mse = mean_squared_error(y_test, y_pred)
    r2 = r2_score(y_test, y_pred)
    
    print(f"Model Training Completed. RMSE: {np.sqrt(mse):.2f}, R2 Score: {r2:.2f}")
    
    # Save model
    joblib.dump(model, 'models/aqi_model.pkl')
    
    return model, np.sqrt(mse), r2

if __name__ == "__main__":
    print("Loading data...")
    df = load_data()
    
    if df is not None:
        print(f"Data loaded. Shape: {df.shape}")
        
        print("Cleaning data...")
        df = clean_data(df)
        print(f"Data cleaned. Shape: {df.shape}")
        
        print("Feature engineering...")
        df = feature_engineering(df)
        
        print("Training model...")
        train_model(df)
        
        print("Analysis pipeline completed.")
