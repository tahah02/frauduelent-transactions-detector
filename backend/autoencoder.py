import os
import json
import logging
import numpy as np
import pandas as pd
import joblib
from sklearn.preprocessing import StandardScaler

os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, Model
from backend.features import get_autoencoder_features
from backend.config import get_config

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

config = get_config()


class TransactionAutoencoder:
    
    def __init__(self, input_dim, encoding_dim=14, hidden_layers=None):
        self.input_dim = input_dim
        self.encoding_dim = encoding_dim
        self.hidden_layers = hidden_layers or [64, 32]
        self.model = None
        self._build_model()
    
    def _build_model(self):
        inputs = keras.Input(shape=(self.input_dim,))
        x = inputs
        
        for units in self.hidden_layers:
            x = layers.Dense(units, activation='relu')(x)
            x = layers.BatchNormalization()(x)
        
        encoded = layers.Dense(self.encoding_dim, activation='relu', name='bottleneck')(x)
        
        x = encoded
        for units in reversed(self.hidden_layers):
            x = layers.Dense(units, activation='relu')(x)
            x = layers.BatchNormalization()(x)
        
        outputs = layers.Dense(self.input_dim, activation='linear')(x)
        
        self.model = Model(inputs, outputs, name='transaction_autoencoder')
        self.model.compile(optimizer='adam', loss='mean_squared_error')
    
    def fit(self, X, epochs=100, batch_size=32, validation_split=0.1, verbose=1):
        early_stopping = keras.callbacks.EarlyStopping(
            monitor='val_loss', patience=5, restore_best_weights=True
        )
        return self.model.fit(
            X, X, epochs=epochs, batch_size=batch_size,
            validation_split=validation_split, callbacks=[early_stopping], verbose=verbose
        )
    
    def predict(self, X):
        return self.model.predict(X, verbose=0)
    
    def compute_reconstruction_error(self, X):
        reconstructed = self.predict(X)
        return np.mean(np.square(X - reconstructed), axis=1)
    
    def save(self, path):
        os.makedirs(os.path.dirname(path) if os.path.dirname(path) else '.', exist_ok=True)
        self.model.save(path)
        logger.info(f"Model saved to {path}")
    
    @classmethod
    def load(cls, path):
        loaded_model = keras.models.load_model(path)
        instance = cls.__new__(cls)
        instance.input_dim = loaded_model.input_shape[1]
        instance.model = loaded_model
        instance.encoding_dim = None
        instance.hidden_layers = None
        logger.info(f"Model loaded from {path}")
        return instance


class AutoencoderInference:  
    FEATURES = get_autoencoder_features()

    def __init__(self):
        self.model = None
        self.scaler = None
        self.threshold_config = None
        self._loaded = False
    
    def load_artifacts(self):
        try:
            model_path = config.AUTOENCODER_MODEL_PATH
            scaler_path = config.AUTOENCODER_SCALER_PATH
            threshold_path = config.AUTOENCODER_THRESHOLD_PATH
            
            if not all(os.path.exists(p) for p in [model_path, scaler_path, threshold_path]):
                return False
            
            self.model = TransactionAutoencoder.load(model_path)
            self.scaler = joblib.load(scaler_path)
            with open(threshold_path, 'r') as f:
                self.threshold_config = json.load(f)
            
            self._loaded = True
            return True
        except Exception as e:
            logger.error(f"Error loading artifacts: {e}")
            return False
    
    def is_available(self):
        return self._loaded and self.model is not None
    
    def score_transaction(self, features):
        if not self._loaded and not self.load_artifacts():
            return None
        
        missing = [f for f in self.FEATURES if f not in features]
        if missing:
            logger.warning(f"Missing features: {missing[:5]}...")
            return None
        
        try:
            feature_vector = np.array([[features.get(f, 0) for f in self.FEATURES]], dtype=np.float32)
            scaled_features = self.scaler.transform(feature_vector)
            error = float(self.model.compute_reconstruction_error(scaled_features)[0])
            
            if np.isnan(error) or np.isinf(error):
                error = 999.0
            
            threshold = self.threshold_config['threshold']
            is_anomaly = error > threshold
            
            reason = None
            if is_anomaly:
                reason = f"Autoencoder anomaly: reconstruction error {error:.4f} exceeds threshold {threshold:.4f}"
            
            return {
                'reconstruction_error': error,
                'threshold': threshold,
                'is_anomaly': is_anomaly,
                'reason': reason
            }
        except Exception as e:
            logger.error(f"Error scoring transaction: {e}")
            return None

def load_data():
    db_featured_path = "data/db_featured_engineered_data.csv"
    if os.path.exists(db_featured_path):
        logger.info(f"Loading database featured data: {db_featured_path}")
        return pd.read_csv(db_featured_path)
    
    if os.path.exists(config.FEATURED_CSV_PATH):
        logger.info(f"Loading fallback data: {config.FEATURED_CSV_PATH}")
        return pd.read_csv(config.FEATURED_CSV_PATH)
    
    return None


def train_model(k=3.0, epochs=100, batch_size=64):
    try:
        logger.info("=" * 50)
        logger.info("AUTOENCODER TRAINING - DATABASE DATA")
        logger.info("=" * 50)
        
        df = load_data()
        if df is None:
            raise FileNotFoundError("Training data not found")
        
        features = get_autoencoder_features()
        missing_features = [f for f in features if f not in df.columns]
        if missing_features:
            logger.error(f"Missing features: {missing_features[:5]}")
            raise ValueError(f"Missing required features: {len(missing_features)} features")
        
        X = df[features].fillna(0)
        

        inf_count = np.isinf(X).sum().sum()
        if inf_count > 0:
            logger.warning(f"Found {inf_count} infinite values, replacing with 0")
            X = X.replace([np.inf, -np.inf], 0)
        
        X = X.values
        n_samples, n_features = X.shape
        logger.info(f"Training on {n_samples:,} samples, {n_features} features")

        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X)
        logger.info(f"Features scaled - range: {X_scaled.min():.2f} to {X_scaled.max():.2f}")

        os.makedirs(os.path.dirname(config.AUTOENCODER_SCALER_PATH), exist_ok=True)
        joblib.dump(scaler, config.AUTOENCODER_SCALER_PATH)
        logger.info(f"Scaler saved: {config.AUTOENCODER_SCALER_PATH}")

        encoding_dim = max(7, n_features // 2)
        logger.info(f"Autoencoder architecture: {n_features} -> {encoding_dim} -> {n_features}")
        
        autoencoder = TransactionAutoencoder(
            input_dim=n_features, encoding_dim=encoding_dim, hidden_layers=[64, 32]
        )
        
        logger.info("Training autoencoder...")
        autoencoder.fit(X_scaled, epochs=epochs, batch_size=batch_size, verbose=1)
        autoencoder.save(config.AUTOENCODER_MODEL_PATH)
        logger.info(f"Model saved: {config.AUTOENCODER_MODEL_PATH}")
        
        # Calculate threshold
        logger.info("Computing reconstruction threshold...")
        errors = autoencoder.compute_reconstruction_error(X_scaled)
        mean_error = float(np.mean(errors))
        std_error = float(np.std(errors))
        threshold = mean_error + k * std_error

        threshold_data = {
            'threshold': threshold,
            'mean': mean_error,
            'std': std_error,
            'k': k,
            'n_samples': n_samples,
            'n_features': n_features,
            'training_date': pd.Timestamp.now().isoformat(),
            'data_source': "data/db_featured_engineered_data.csv"
        }
        
        with open(config.AUTOENCODER_THRESHOLD_PATH, 'w') as f:
            json.dump(threshold_data, f, indent=2)
        
        logger.info(f"Threshold saved: {config.AUTOENCODER_THRESHOLD_PATH}")
        logger.info("=" * 50)
        logger.info(f"AUTOENCODER TRAINING COMPLETED!")
        logger.info(f"Samples: {n_samples:,} | Features: {n_features}")
        logger.info(f"Threshold: {threshold:.4f} | Mean Error: {mean_error:.4f}")
        logger.info("=" * 50)
        
        return autoencoder
        
    except Exception as e:
        logger.error(f"Autoencoder training failed: {e}")
        raise


if __name__ == "__main__":
    train_model()