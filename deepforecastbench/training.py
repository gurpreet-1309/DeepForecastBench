def train_model(model, X_train, y_train, X_val, y_val, epochs, batch_size):

    model.fit(
        X_train,
        y_train,
        epochs=epochs,
        batch_size=batch_size,
        validation_data=(X_val, y_val),
        verbose=0
    )

    return model