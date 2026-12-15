
import os
import sys
import numpy as np
from flask import Flask, request, jsonify, render_template
import joblib
import pandas as pd
from flask_cors import CORS

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(BASE_DIR)
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

from keras_numpy_fallback import load_keras_numpy_model

# Initialize Flask app
app = Flask(__name__)
CORS(app) # Enable Cross-Origin Resource Sharing

# Load the trained model and scaler
model_path = os.path.join(BASE_DIR, 'crude_oil_lstm_model.keras')
try:
    if os.environ.get('USE_TENSORFLOW') == '1':
        import tensorflow as tf
        model = tf.keras.models.load_model(model_path)
        print("Model loaded via TensorFlow.")
    else:
        try:
            model = load_keras_numpy_model(model_path)
            print("Model loaded via NumPy Keras inference.")
        except Exception as numpy_err:
            import tensorflow as tf
            model = tf.keras.models.load_model(model_path)
            print(f"Model loaded via TensorFlow (NumPy fallback skipped: {numpy_err}).")
    scaler = joblib.load(os.path.join(BASE_DIR, 'scaler.gz'))
    print("Scaler loaded successfully.")
except Exception as e:
    print(f"Error loading model or scaler: {e}")
    model = None
    scaler = None

# Load historical data for context
try:
    df = pd.read_csv(os.path.join(PROJECT_ROOT, 'data', 'processed_crude_oil_price.csv'), index_col='date', parse_dates=True)
    price_series = df[['price']].dropna()
    print("Historical data loaded successfully.")
except Exception as e:
    print(f"Error loading historical data: {e}")
    price_series = None

def create_dataset(dataset, time_step=1):
    """Creates a dataset for the LSTM model."""
    dataX, dataY = [], []
    for i in range(len(dataset) - time_step):
        a = dataset[i:(i + time_step), 0]
        dataX.append(a)
        dataY.append(dataset[i + time_step, 0])
    return np.array(dataX), np.array(dataY)

@app.route('/')
def home():
    """Serves the main HTML page."""
    return render_template('index.html')

@app.route('/api/get_predictions', methods=['GET'])
def get_predictions():
    """API endpoint to get historical data and model predictions."""
    if model is None or scaler is None or price_series is None:
        return jsonify({'error': 'Model, scaler, or data not loaded properly.'}), 500

    time_step = 60
    if len(price_series) <= time_step:
        return jsonify({'error': 'Insufficient historical data for predictions.'}), 500

    # Prepare data
    scaled_data = scaler.transform(price_series)
    X, y = create_dataset(scaled_data, time_step)
    X = X.reshape(X.shape[0], X.shape[1], 1)

    # Make predictions
    predictions_scaled = model.predict(X)
    predictions = scaler.inverse_transform(predictions_scaled)

    # Prepare data for JSON response
    historical_dates = price_series.index.strftime('%Y-%m-%d').tolist()
    historical_prices = price_series['price'].tolist()

    # Align predictions with dates
    prediction_dates = price_series.index[time_step:].strftime('%Y-%m-%d').tolist()

    # Get latest price and forecasted price
    latest_price = float(historical_prices[-1])
    # The last prediction corresponds to the day after the last day in our dataset
    # We need to predict one step into the future
    last_60_days = scaled_data[-time_step:]
    last_60_days = last_60_days.reshape(1, time_step, 1)
    next_day_prediction_scaled = model.predict(last_60_days)
    next_day_prediction = float(scaler.inverse_transform(next_day_prediction_scaled)[0][0])

    # Calculate accuracy
    y_actual = scaler.inverse_transform(y.reshape(-1, 1))
    non_zero = y_actual != 0
    mape = float(np.mean(np.abs((y_actual[non_zero] - predictions[non_zero]) / y_actual[non_zero])) * 100) if np.any(non_zero) else 0.0
    accuracy = float(100 - mape)

    return jsonify({
        'historical_dates': historical_dates,
        'historical_prices': historical_prices,
        'prediction_dates': prediction_dates,
        'predictions': predictions.flatten().tolist(),
        'latest_price': latest_price,
        'forecasted_price': next_day_prediction,
        'accuracy': accuracy
    })

if __name__ == '__main__':
    app.run(debug=True, port=5000)

