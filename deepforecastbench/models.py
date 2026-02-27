from tensorflow.keras.models import Model, Sequential
from tensorflow.keras.layers import (
    Input, Dense, LSTM,
    Conv1D, Dropout,
    LayerNormalization
)
from tensorflow.keras.optimizers import Adam


def build_lstm(input_shape, config):
    model = Sequential([
        LSTM(config.hidden_units, input_shape=input_shape),
        Dense(1)
    ])
    model.compile(
        optimizer=Adam(learning_rate=config.learning_rate),
        loss='mse'
    )
    return model


def build_lstm_dense(input_shape, config):
    model = Sequential([
        LSTM(config.hidden_units, input_shape=input_shape),
        Dense(config.hidden_units, activation='relu'),
        Dense(1)
    ])
    model.compile(
        optimizer=Adam(learning_rate=config.learning_rate),
        loss='mse'
    )
    return model


def build_tcn(input_shape, config):
    inputs = Input(shape=input_shape)

    x = Conv1D(config.hidden_units, 3, padding='causal',
               dilation_rate=1, activation='relu')(inputs)
    x = Conv1D(config.hidden_units, 3, padding='causal',
               dilation_rate=2, activation='relu')(x)

    x = LayerNormalization()(x)
    x = Dropout(config.dropout)(x)
    x = Dense(1)(x[:, -1, :])

    model = Model(inputs, x)
    model.compile(
        optimizer=Adam(learning_rate=config.learning_rate),
        loss='mse'
    )
    return model


def build_hybrid(input_shape, config):
    inputs = Input(shape=input_shape)

    x = Conv1D(config.hidden_units, 3, padding='causal',
               dilation_rate=1, activation='relu')(inputs)
    x = Conv1D(config.hidden_units, 3, padding='causal',
               dilation_rate=2, activation='relu')(x)

    x = LayerNormalization()(x)
    x = LSTM(config.hidden_units)(x)
    outputs = Dense(1)(x)

    model = Model(inputs, outputs)
    model.compile(
        optimizer=Adam(learning_rate=config.learning_rate),
        loss='mse'
    )
    return model