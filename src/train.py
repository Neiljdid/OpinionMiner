import os
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix

from src.data_loader import load_dataset
from src.preprocessing import preprocess_text
from src.logger import get_logger

logger = get_logger(__name__)

def perform_eda(df, output_dir="outputs"):
    os.makedirs(output_dir, exist_ok=True)
    
    # Class distribution
    plt.figure(figsize=(8, 6))
    sns.countplot(data=df, x='sentiment')
    plt.title('Sentiment Class Distribution')
    plt.savefig(f"{output_dir}/class_distribution.png")
    plt.close()
    
    # Text length analysis
    df['text_length'] = df['text'].apply(lambda x: len(str(x)))
    plt.figure(figsize=(8, 6))
    sns.histplot(data=df, x='text_length', hue='sentiment', bins=50, kde=True)
    plt.title('Text Length Distribution by Sentiment')
    plt.savefig(f"{output_dir}/text_length_distribution.png")
    plt.close()
    logger.info(f"EDA plots saved to {output_dir}")

def evaluate_model(y_true, y_pred, model_name):
    acc = accuracy_score(y_true, y_pred)
    prec = precision_score(y_true, y_pred, average='macro', zero_division=0)
    rec = recall_score(y_true, y_pred, average='macro', zero_division=0)
    f1 = f1_score(y_true, y_pred, average='macro', zero_division=0)
    
    logger.info(f"--- {model_name} ---")
    logger.info(f"Accuracy : {acc:.4f}")
    logger.info(f"Precision: {prec:.4f}")
    logger.info(f"Recall   : {rec:.4f}")
    logger.info(f"F1-Score : {f1:.4f}")
    
    return {'accuracy': acc, 'precision': prec, 'recall': rec, 'f1': f1}

def train():
    logger.info("Starting training pipeline...")
    
    # 1. Load Data
    df = load_dataset()
    
    # 2. EDA
    perform_eda(df)
    
    # 3. Preprocessing
    logger.info("Preprocessing text data...")
    df['clean_text'] = df['text'].apply(preprocess_text)
    
    # 4. Feature Engineering
    logger.info("Extracting features using TF-IDF...")
    vectorizer = TfidfVectorizer(max_features=5000)
    X = vectorizer.fit_transform(df['clean_text'])
    y = df['sentiment']
    
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    
    # 5. Model Training & Comparison
    models = {
        'Naive_Bayes': MultinomialNB(),
        'Logistic_Regression': LogisticRegression(max_iter=1000),
        'SVM': LinearSVC()
    }
    
    for name, model in models.items():
        logger.info(f"Training {name}...")
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)
        evaluate_model(y_test, y_pred, name)
        
        # Confusion Matrix
        cm = confusion_matrix(y_test, y_pred, labels=model.classes_)
        plt.figure(figsize=(6, 5))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                    xticklabels=model.classes_, yticklabels=model.classes_)
        plt.title(f'Confusion Matrix - {name}')
        plt.ylabel('Actual')
        plt.xlabel('Predicted')
        plt.savefig(f"outputs/cm_{name}.png")
        plt.close()

    # 6. Hyperparameter Tuning on Best Architecture (Logistic Regression generally works well)
    logger.info("Starting Hyperparameter Tuning for Logistic Regression...")
    param_grid = {'C': [0.1, 1, 10]}
    grid = GridSearchCV(LogisticRegression(max_iter=1000), param_grid, cv=3, scoring='accuracy')
    grid.fit(X_train, y_train)
    
    logger.info(f"Best parameters: {grid.best_params_}")
    best_model = grid.best_estimator_
    
    y_pred_best = best_model.predict(X_test)
    logger.info("--- Best Tuned Model Evaluation ---")
    evaluate_model(y_test, y_pred_best, "Tuned Logistic Regression")
    
    # 7. Final Model Saving
    os.makedirs("models", exist_ok=True)
    joblib.dump(best_model, "models/best_model.pkl")
    joblib.dump(vectorizer, "models/tfidf_vectorizer.pkl")
    logger.info("Model and vectorizer saved to 'models/' directory.")

if __name__ == "__main__":
    train()
