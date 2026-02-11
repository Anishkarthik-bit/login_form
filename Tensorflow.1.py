from tensorflow.keras.models import load_model
import numpy as np

def make_predictions(model_path, X_test, scaler):
    """
    Load model and make predictions.
    Args:
        model_path (str): Path to saved model (.h5).
        X_test (np.array): Test input sequences.
        scaler: MinMaxScaler object to inverse transform predictions.
    Returns:
        predictions: Unscaled predictions.
    """
    # Load model
    model = load_model(model_path)
    
    # Predict
    predictions = model.predict(X_test)
    
    # Inverse transform predictions
    predictions = scaler.inverse_transform(predictions)
    
    return predictions

if __name__ == "__main__":
    # Load test data and scaler
    X_test = np.load('X.npy')[-100:]  # Example: last 100 sequences
    scaler = np.load('scaler.npy', allow_pickle=True)
    
    # Make predictions
    try:
        predictions = make_predictions('lstm_model.h5', X_test, scaler)
        print("Sample predictions:", predictions[:5])
    except Exception as e:
        print(f"Prediction error: {e}")