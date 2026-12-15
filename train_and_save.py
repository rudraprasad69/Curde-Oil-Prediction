
import os
import pandas as pd
import numpy as np
from sklearn.preprocessing import MinMaxScaler
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense
import joblib

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# Load the processed dataset
file_path = os.path.join(BASE_DIR, 'data', 'processed_crude_oil_price.csv')
df = pd.read_csv(file_path, index_col='date', parse_dates=True, engine='python')

# We will use the original 'price' column for the LSTM
price_series = df[['price']].dropna()

# Initialize the scaler to transform data to a range between 0 and 1
scaler = MinMaxScaler(feature_range=(0, 1))

# Fit the scaler to the data and transform it
scaled_data = scaler.fit_transform(price_series)

# Split the scaled data into 80% training and 20% testing
split_point = int(len(scaled_data) * 0.8)
train_data = scaled_data[0:split_point, :]
test_data = scaled_data[split_point:len(scaled_data), :]

# This function converts an array of values into a dataset matrix
def create_dataset(dataset, time_step=1):
    dataX, dataY = [], []
    for i in range(len(dataset)-time_step):
        a = dataset[i:(i+time_step), 0]   # Take 60 previous prices (i to i+59)
        dataX.append(a)
        dataY.append(dataset[i + time_step, 0]) # Take the 61st price
    return np.array(dataX), np.array(dataY)

# Define the look-back period
time_step = 60

# Create the training and testing datasets with the look-back period
X_train, y_train = create_dataset(train_data, time_step)
X_test, y_test = create_dataset(test_data, time_step)

# Reshape the input data to be 3-dimensional [samples, time steps, features]
# This is the format required by the LSTM layer
X_train = X_train.reshape(X_train.shape[0], X_train.shape[1], 1)
X_test = X_test.reshape(X_test.shape[0], X_test.shape[1], 1)

# Build the LSTM model architecture
model = Sequential()
model.add(LSTM(50, return_sequences=True, input_shape=(time_step, 1)))
model.add(LSTM(50, return_sequences=False))
model.add(Dense(25))
model.add(Dense(1))

# Compile the model with an optimizer and a loss function
model.compile(optimizer='adam', loss='mean_squared_error')

# Train the model
model.fit(X_train, y_train, 
          validation_data=(X_test, y_test), 
          epochs=100, 
          batch_size=64, 
          verbose=1)

# Save the trained model and scaler to the backend directory
backend_dir = os.path.join(BASE_DIR, 'backend')
os.makedirs(backend_dir, exist_ok=True)
model.save(os.path.join(backend_dir, 'crude_oil_lstm_model.keras'))

# Save the scaler object
joblib.dump(scaler, os.path.join(backend_dir, 'scaler.gz'))

print("Model and scaler saved successfully.")
