import numpy as np

from sklearn.model_selection import train_test_split

from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import (
    LSTM,
    Dense,
    Dropout
)
from tensorflow.keras.callbacks import EarlyStopping



X = np.load("X.npy")
y = np.load("y.npy")

print("X Shape:", X.shape)
print("y Shape:", y.shape)



X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    shuffle=False
)

print("Train:", X_train.shape)
print("Test :", X_test.shape)



model = Sequential()

model.add(
    LSTM(
        64,
        return_sequences=True,
        input_shape=(X_train.shape[1], 1)
    )
)

model.add(
    Dropout(0.2)
)

model.add(
    LSTM(64)
)

model.add(
    Dropout(0.2)
)

model.add(
    Dense(25)
)

model.add(
    Dense(1)
)



model.compile(
    optimizer="adam",
    loss="mean_squared_error"
)



early_stop = EarlyStopping(
    monitor="val_loss",
    patience=10,
    restore_best_weights=True
)



history = model.fit(
    X_train,
    y_train,
    validation_data=(X_test, y_test),
    epochs=50,
    batch_size=32,
    callbacks=[early_stop]
)



loss = model.evaluate(
    X_test,
    y_test
)

print("\nTest Loss:", loss)



model.save(
    "stock_model.keras"
)

print("\nModel Saved Successfully")