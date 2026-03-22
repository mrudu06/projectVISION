import pandas as pd
import numpy as np
import re
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
import tensorflow as tf
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Embedding, Bidirectional, LSTM, Dense, GlobalMaxPooling1D, SpatialDropout1D, Dropout
import keras_tuner as kt

# 1. Data Preprocessing
def clean_text(text):
    if not isinstance(text, str):
        return ""
    text = text.lower()
    text = re.sub(r'http\S+|www\S+|https\S+', '', text, flags=re.MULTILINE) # Removes URLs
    text = re.sub(r'[^\w\s]', '', text) # Removes punctuation
    text = re.sub(r'\s+', ' ', text).strip() # Removes extra spaces
    return text

def load_and_preprocess_data(csv_path):
    print("Loading data...")
    df = pd.read_csv(csv_path)

    # Need 'Headline' and 'Body'
    if 'Headline' not in df.columns or 'Body' not in df.columns:
        raise ValueError("Dataset must contain 'Headline' and 'Body' columns.")
        
    df['Headline'] = df['Headline'].fillna('')
    df['Body'] = df['Body'].fillna('')
    
    # Combine headline and body
    df['text'] = df['Headline'] + " " + df['Body']

    print("Cleaning text (lowercasing, removing URLs and punctuation)...")
    df['clean_text'] = df['text'].apply(clean_text)

    # Tokenization and Padding
    max_words = 10000
    max_len = 200

    print("Tokenizing and padding sequences...")
    tokenizer = Tokenizer(num_words=max_words, oov_token='<OOV>')
    tokenizer.fit_on_texts(df['clean_text'])
    sequences = tokenizer.texts_to_sequences(df['clean_text'])
    X = pad_sequences(sequences, maxlen=max_len, padding='post', truncating='post')

    # Binary Encoding for labels
    if 'Label' not in df.columns:
        raise ValueError("Dataset must contain a 'Label' column.")
        
    # If the label is categorical (e.g. 'FAKE'/'REAL'), encode to 1 and 0
    if df['Label'].dtype == 'O':
        df['Label'] = df['Label'].astype('category').cat.codes
    y = df['Label'].values

    # Train/Test Split (80/20)
    print("Splitting data into 80/20 train/test sets...")
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    return X_train, X_test, y_train, y_test, max_words, max_len

# 2. Model Architecture
def build_model(hp):
    max_words = 10000
    max_len = 200
    
    model = Sequential()
    
    # Hyperparameter 1: Embedding dimension
    hp_embedding_dim = hp.Int('embedding_dim', min_value=32, max_value=128, step=32)
    model.add(Embedding(input_dim=max_words, output_dim=hp_embedding_dim, input_length=max_len))
    
    # Spatial dropout drops entire 1D feature maps to prevent overfitting on specific words
    model.add(SpatialDropout1D(0.2))
    
    # Hyperparameter 2: LSTM hidden units, returning sequences for Max Pooling
    hp_lstm_units = hp.Int('lstm_units', min_value=32, max_value=128, step=32)
    model.add(Bidirectional(LSTM(units=hp_lstm_units, return_sequences=True, dropout=0.2, recurrent_dropout=0.2)))
    model.add(GlobalMaxPooling1D())
    
    # Add a Dense intermediate layer with dropout for richer non-linear representation
    hp_dense_units = hp.Int('dense_units', min_value=32, max_value=64, step=32)
    model.add(Dense(hp_dense_units, activation='relu'))
    model.add(Dropout(0.5))
    
    # Dense Output (sigmoid)
    model.add(Dense(1, activation='sigmoid'))
    
    # Hyperparameter 3: Learning rate
    hp_learning_rate = hp.Choice('learning_rate', values=[1e-2, 1e-3, 1e-4])
    
    model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=hp_learning_rate),
                  loss='binary_crossentropy',
                  metrics=['accuracy'])
    return model

if __name__ == "__main__":
    csv_path = 'data/data.csv'
    
    # 1. Preprocessing
    X_train, X_test, y_train, y_test, max_words, max_len = load_and_preprocess_data(csv_path)

    # 3. Hyperparameter Tuning using keras-tuner
    print("\n--- Starting Hyperparameter Tuning ---")
    tuner = kt.RandomSearch(
        build_model,
        objective='val_accuracy',
        max_trials=3, # Explore 3 different hyperparameter configurations
        executions_per_trial=1,
        directory='tuner_results',
        project_name='fake_news_bilstm',
        overwrite=True
    )

    # Early stopping to prevent over-training during tuning
    stop_early = tf.keras.callbacks.EarlyStopping(monitor='val_loss', patience=2)

    tuner.search(X_train, y_train, epochs=3, validation_split=0.2, callbacks=[stop_early])

    # Get optimal hyperparameters
    best_hps = tuner.get_best_hyperparameters(num_trials=1)[0]
    print("\n--- Hyperparameter Tuning Complete ---")
    print(f"Optimal Embedding Dim: {best_hps.get('embedding_dim')}")
    print(f"Optimal LSTM Units: {best_hps.get('lstm_units')}")
    print(f"Optimal Learning Rate: {best_hps.get('learning_rate')}")

    # 4. Training & Evaluation
    print("\n--- Training the Best Model ---")
    best_model = tuner.hypermodel.build(best_hps)
    history = best_model.fit(X_train, y_train, epochs=5, validation_split=0.2, callbacks=[stop_early])

    print("\n--- Evaluating on Test Set ---")
    y_pred_probs = best_model.predict(X_test)
    y_pred = (y_pred_probs > 0.5).astype(int).flatten()

    # Calculate metrics
    accuracy = accuracy_score(y_test, y_pred)
    precision = precision_score(y_test, y_pred)
    recall = recall_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred)
    cm = confusion_matrix(y_test, y_pred)

    print(f"\n===== Final Evaluation Metrics =====")
    print(f"Accuracy:  {accuracy:.4f}")
    print(f"Precision: {precision:.4f}")
    print(f"Recall:    {recall:.4f}")
    print(f"F1-Score:  {f1:.4f}")
    print("\nConfusion Matrix:")
    print(cm)
    print("====================================")
