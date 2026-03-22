# projectVISION: Fake News Detection Pipeline

This project implements a robust fake news detection system using Natural Language Processing (NLP) and Deep Learning. It features a Bidirectional LSTM (BiLSTM) model capable of capturing complex semantic relationships and long-term dependencies in news articles to effectively classify them as real or fake.

## Features

- **End-to-End Pipeline**: Includes text preprocessing (cleaning, tokenization, padding), model architecture, hyperparameter tuning, and comprehensive evaluation.
- **Advanced Architecture**: Utilizes a Bidirectional LSTM to process context from both directions, significantly outperforming simple RNN architectures for long-form text like news bodies.
- **Automated Tuning**: Integrates `keras-tuner` for dynamic optimization, automatically finding the best settings for embedding dimensions, LSTM units, and learning rates.
- **Detailed Evaluation**: Outputs key metrics including Accuracy, Precision, Recall, F1-Score, and a Confusion Matrix—essential for calibrating the system for real-world deployment.

## Project Structure

- `main.py`: The core pipeline script containing the data cleaning, model building, hyperparameter tuning, and model evaluation code.
- `report.md`: A detailed analytical report discussing the rationale behind the BiLSTM architecture, the importance of hyperparameter tuning, and the practical implications of the achieved evaluation metrics.
- `requirements.txt`: Locked Python package dependencies needed to reproduce the environment.
- `data/`: Directory structure intended for raw and processed datasets.
- `models/`: Directory structure intended for saving trained model artifacts.

## Prerequisites

To replicate the project, ensure you have Python installed and run the following command to download the necessary libraries (`tensorflow`, `keras-tuner`, `scikit-learn`, `pandas`, `numpy`):

```bash
pip install -r requirements.txt
```

## Setup & Usage

1. **Add the Data**: Download or construct your dataset and place it in the root of the project as `data.csv`. The dataset must contain `Headline`, `Body`, and `Label` columns.
2. **Run the Pipeline**: Execute the training and evaluation script:
   ```bash
   python main.py
   ```
   
Running the pipeline will automatically tokenize the dataset, search for the most optimal model hyperparameters using Random Search, train the final model, and evaluate it on a 20% validation test split.
