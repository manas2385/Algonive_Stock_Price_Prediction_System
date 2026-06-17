import numpy as np

from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import (
    LSTM,
    Dense,
    Dropout
)

from tensorflow.keras.callbacks import (
    EarlyStopping
)

# =====================================
# Load
# =====================================

X = np.load(
    "X_combined.npy"
)

y = np.load(
    "y_combined.npy"
)

print(X.shape)
print(y.shape)

# =====================================
# Time-Series Split
# =====================================

split = int(
    len(X) * 0.8
)

X_train = X[:split]
X_test = X[split:]

y_train = y[:split]
y_test = y[split:]

# =====================================
# Model
# =====================================

model = Sequential()

model.add(
    LSTM(
        128,
        return_sequences=True,
        input_shape=(60,1)
    )
)

model.add(
    Dropout(0.2)
)

model.add(
    LSTM(128)
)

model.add(
    Dropout(0.2)
)

model.add(
    Dense(64)
)

model.add(
    Dense(1)
)

model.compile(
    optimizer="adam",
    loss="mean_squared_error"
)

# =====================================
# Train
# =====================================

early_stop = EarlyStopping(
    monitor="val_loss",
    patience=10,
    restore_best_weights=True
)

history = model.fit(
    X_train,
    y_train,
    validation_data=(
        X_test,
        y_test
    ),
    epochs=100,
    batch_size=64,
    callbacks=[early_stop]
)

# =====================================
# Evaluate
# =====================================

loss = model.evaluate(
    X_test,
    y_test
)

print(
    "\nFinal Loss:",
    loss
)

model.save(
    "stock_model_combined.keras"
)

print(
    "\nCombined model saved."
)
