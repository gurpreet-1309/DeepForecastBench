import numpy as np

from .config import Config
from .data_loader import download_data
from .preprocessing import feature_engineering, scale_features
from .sequence import create_sequences
from .factory import ModelFactory
from .training import train_model
from .evaluation import evaluate_metrics


class ForecastPipeline:

    def __init__(self, config: Config):
        self.config = config

    def run(self, model_name="lstm-dense"):

        df = download_data(self.config.ticker, self.config.period)
        df = feature_engineering(df)

        features = ['Open','High','Low','Close','Volume','Return','Volatility']
        scaled_df, scaler = scale_features(df, features)

        X, y = create_sequences(scaled_df, 'Close', self.config.window)

        split = int((1 - self.config.test_split) * len(X))
        X_train, X_test = X[:split], X[split:]
        y_train, y_test = y[:split], y[split:]

        model = ModelFactory.create(
            model_name,
            X_train.shape[1:],
            self.config
        )

        model = train_model(
            model,
            X_train,
            y_train,
            X_test,
            y_test,
            epochs=self.config.epochs,
            batch_size=self.config.batch_size
        )

        predictions = model.predict(X_test).flatten()

        rmse, mae, mape, r2 = evaluate_metrics(y_test, predictions)

        return {
            "RMSE": rmse,
            "MAE": mae,
            "MAPE": mape,
            "R2": r2
        }