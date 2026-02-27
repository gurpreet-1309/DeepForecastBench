from .models import (
    build_lstm,
    build_lstm_dense,
    build_tcn,
    build_hybrid
)

class ModelFactory:

    @staticmethod
    def create(name, input_shape, config):

        name = name.lower()

        if name == "lstm":
            return build_lstm(input_shape, config)

        elif name == "lstm-dense":
            return build_lstm_dense(input_shape, config)

        elif name == "tcn":
            return build_tcn(input_shape, config)

        elif name == "hybrid":
            return build_hybrid(input_shape, config)

        else:
            raise ValueError("Unknown model type.")