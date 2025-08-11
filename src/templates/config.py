import os

class Config:
    SECRET_KEY = os.environ.get('SECRET_KEY') or 'your-secret-key-here'
    DATA_FOLDER = 'data'
    MODEL_FOLDER = 'models'
    
    # Data collection settings
    MAX_PAGES_PIB = 5
    MAX_ARTICLES_PER_SOURCE = 50
    SCRAPING_DELAY = 2  # seconds between requests
    
    # Model training settings
    TEST_SIZE = 0.2
    RANDOM_STATE = 42
    CV_FOLDS = 5
    
    # TF-IDF settings
    MAX_FEATURES = 2000
    NGRAM_RANGE = (1, 3)
    MIN_DF = 2
    MAX_DF = 0.8
