import re
import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from .logger import get_logger

logger = get_logger(__name__)

def download_nltk_data():
    resources = [
        ('corpora/stopwords', 'stopwords'),
        ('corpora/wordnet', 'wordnet'),
        ('tokenizers/punkt', 'punkt'),
        ('tokenizers/punkt_tab', 'punkt_tab')
    ]
    for resource_path, resource_name in resources:
        try:
            nltk.data.find(resource_path)
        except LookupError:
            nltk.download(resource_name, quiet=True)

download_nltk_data()

def preprocess_text(text: str) -> str:
    """
    Preprocess text by lowercasing, removing punctuation, 
    tokenizing, removing stopwords, and lemmatizing.
    """
    if not isinstance(text, str):
        return ""
    
    # Lowercase
    text = text.lower()
    
    # Remove punctuation & special characters
    text = re.sub(r'[^\w\s]', '', text)
    
    # Tokenization
    tokens = nltk.word_tokenize(text)
    
    # Stopwords
    stop_words = set(stopwords.words('english'))
    tokens = [word for word in tokens if word not in stop_words]
    
    # Lemmatization
    lemmatizer = WordNetLemmatizer()
    tokens = [lemmatizer.lemmatize(word) for word in tokens]
    
    return ' '.join(tokens)
