import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler

def feature_engineering(df):
    df['Return'] = np.log(df['Close'] / df['Close'].shift(1))
    df['Volatility'] = df['Return'].rolling(10).std()
    df.dropna(inplace=True)
    return df

def scale_features(df, features):
    scaler = MinMaxScaler()
    scaled = scaler.fit_transform(df[features])
    scaled_df = pd.DataFrame(
        scaled,
        index=df.index,
        columns=features
    )
    return scaled_df, scaler