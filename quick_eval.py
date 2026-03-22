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
import os

def clean_text(text):
    if not isinstance(text, str):
        return ""
    text = text.lower()
    text = re.sub(r'http\S+|www\S+|https\S+', '', text, flags=re.MULTILINE)
    text = re.sub(r'[^\w\s]', '', text)
    text = re.sub(r'\s+', ' ', text).strip()
    return text

def load_and_preprocess_data(csv_path):
    print("Loading data...")
    # Fast track for quick results: Only load 1000 rows
    df = pd.read_csv(csv_path, nrows=1000)
    print(f"Loaded {len(df)} rows for quick evaluation.")

    if 'Headline' not in df.columns or 'Body' not in df.columns:
        raise ValueError("Dataset must contain 'Headline' and 'Body' columns.")
        
    df['Headline'] = df['Headline'].fillna('')
    df['Body'] = df['Body'].fillna('')
    df['text'] = df['Headline'] + " " + df['Body']

    print("Cleaning text...")
    df['clean_text'] = df['text'].apply(clean_text)

    max_words = 10000
    max_len = 200

    print("Tokenizing and padding sequences...")
    tokenizer = Tokenizer(num_words=max_words, oov_token='<OOV>')
    tokenizer.fit_on_texts(df['clean_text'])
    sequences = tokenizer.texts_to_sequences(df['clean_text'])
    X = pad_sequences(sequences, maxlen=max_len, padding='post', truncating='post')

    if 'Label' not in df.columns:
        raise ValueError("Dataset must contain a 'Label' column.")
        
    if df['Label'].dtype == 'O':
        df['Label'] = df['Label'].astype('category').cat.codes
    y = df['Label'].values

    print("Splitting data...")
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    return X_train, X_test, y_train, y_test, max_words, max_len

def build_model(hp):
    max_words = 10000
    max_len = 200
    
    model = Sequential()
    hp_embedding_dim = hp.Int('embedding_dim', min_value=32, max_value=64, step=32)
    model.add(Embedding(input_dim=max_words, output_dim=hp_embedding_dim, input_length=max_len))
    model.add(SpatialDropout1D(0.2))
    hp_lstm_units = hp.Int('lstm_units', min_value=32, max_value=64, step=32)
    model.add(Bidirectional(LSTM(units=hp_lstm_units, return_sequences=True, dropout=0.2, recurrent_dropout=0.2)))
    model.add(GlobalMaxPooling1D())
    hp_dense_units = hp.Int('dense_units', min_value=32, max_value=64, step=32)
    model.add(Dense(hp_dense_units, activation='relu'))
    model.add(Dropout(0.5))
    model.add(Dense(1, activation='sigmoid'))
    hp_learning_rate = hp.Choice('learning_rate', values=[1e-3])
    
    model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=hp_learning_rate),
                  loss='binary_crossentropy',
                  metrics=['accuracy'])
    return model

if __name__ == "__main__":
    csv_path = 'data/data.csv'
    
    X_train, X_test, y_train, y_test, max_words, max_len = load_and_preprocess_data(csv_path)

    print("\n--- Starting Quick Hyperparameter Tuning ---")
    tuner = kt.RandomSearch(
        build_model,
        objective='val_accuracy',
        max_trials=1, 
        executions_per_trial=1,
        directory='tuner_results_quick',
        project_name='fake_news_bilstm_quick',
        overwrite=True
    )

    stop_early = tf.keras.callbacks.EarlyStopping(monitor='val_loss', patience=1)

    tuner.search(X_train, y_train, epochs=1, validation_split=0.2, callbacks=[stop_early])

    best_hps = tuner.get_best_hyperparameters(num_trials=1)[0]
    print("\n--- Quick Tuning Complete ---")
    
    print("\n--- Training the Best Model (1 Epoch) ---")
    best_model = tuner.hypermodel.build(best_hps)
    history = best_model.fit(X_train, y_train, epochs=1, validation_split=0.2, callbacks=[stop_early])

    print("\n--- Evaluating on Test Set ---")
    y_pred_probs = best_model.predict(X_test)
    y_pred = (y_pred_probs > 0.5).astype(int).flatten()

    accuracy = accuracy_score(y_test, y_pred)
    precision = precision_score(y_test, y_pred)
    recall = recall_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred)
    cm = confusion_matrix(y_test, y_pred)

    print(f"\n===== Final Evaluation Metrics (QUICK TEST) =====")
    print(f"Accuracy:  {accuracy:.4f}")
    print(f"Precision: {precision:.4f}")
    print(f"Recall:    {recall:.4f}")
    print(f"F1-Score:  {f1:.4f}")
    print("\nConfusion Matrix:")
    print(cm)
    print("=================================================")
