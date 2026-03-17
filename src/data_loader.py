import pandas as pd
from .logger import get_logger

logger = get_logger(__name__)

def load_dataset(sample_size=None):
    """
    Downloads and loads the Twitter US Airline Sentiment Dataset.
    Contains sentiments: positive, negative, neutral.
    """
    url = "https://raw.githubusercontent.com/satyajeetkrjha/kaggle-Twitter-US-Airline-Sentiment-/master/Tweets.csv"
    logger.info(f"Downloading dataset from {url}")
    try:
        df = pd.read_csv(url)
        df = df[['text', 'airline_sentiment']]
        df.rename(columns={'airline_sentiment': 'sentiment'}, inplace=True)
        
        # Drop rows with missing values
        df.dropna(subset=['text', 'sentiment'], inplace=True)
        
        logger.info(f"Dataset loaded. Original shape: {df.shape}")
        
        if sample_size and sample_size < len(df):
            df = df.sample(sample_size, random_state=42)
            logger.info(f"Sampled dataset. New shape: {df.shape}")
            
        return df
    except Exception as e:
        logger.error(f"Error loading dataset: {e}")
        raise e
