import pandas as pd
import numpy as np
import re
import nltk
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
from nltk.stem import PorterStemmer
from sklearn.feature_extraction.text import TfidfVectorizer
import pickle

class NavalTextPreprocessor:
    def __init__(self):
        # Download required NLTK data
        nltk.download('punkt_tab', quiet=True)
        nltk.download('stopwords', quiet=True)
        nltk.download('wordnet', quiet=True)
        
        self.stemmer = PorterStemmer()
        self.stop_words = set(stopwords.words('english'))
        
        # Naval-specific terms to preserve
        self.naval_terms = {
            'ins', 'naval', 'navy', 'ship', 'vessel', 'submarine', 'frigate', 'destroyer',
            'patrol', 'surveillance', 'radar', 'sonar', 'maritime', 'fleet', 'carrier',
            'operational', 'mission', 'exercise', 'deployment', 'sector', 'coordinates',
            'nautical', 'bearing', 'intercept', 'reconnaissance', 'intelligence'
        }
        
        # Remove naval terms from stopwords
        self.stop_words = self.stop_words - self.naval_terms
    
    def clean_text(self, text):
        """Clean and normalize text content"""
        if pd.isna(text):
            return ""
        
        # Convert to lowercase
        text = str(text).lower()
        
        # Preserve naval ship names (INS patterns)
        text = re.sub(r'ins\s+([a-zA-Z]+)', r'ins_\1', text)
        
        # Normalize coordinates
        text = re.sub(r'\d+\.\d+°[ns]', 'coordinate_lat', text)
        text = re.sub(r'\d+\.\d+°[ew]', 'coordinate_lon', text)
        
        # Remove special characters but preserve hyphens and underscores
        text = re.sub(r'[^a-zA-Z0-9\s\-_]', ' ', text)
        
        # Remove extra whitespace
        text = re.sub(r'\s+', ' ', text).strip()
        
        return text
    
    def tokenize_and_filter(self, text):
        """Tokenize text and apply filtering"""
        try:
            tokens = word_tokenize(text)
        except:
            tokens = text.split()
        
        # Filter tokens
        filtered_tokens = []
        for token in tokens:
            if (len(token) > 2 and 
                (token not in self.stop_words or token in self.naval_terms) and
                not token.isdigit()):
                filtered_tokens.append(token)
        
        return filtered_tokens
    
    def preprocess_document(self, text):
        """Complete preprocessing pipeline for a single document"""
        # Clean text
        cleaned = self.clean_text(text)
        
        # Tokenize and filter
        tokens = self.tokenize_and_filter(cleaned)
        
        # Join back to string
        processed = ' '.join(tokens)
        
        return processed
    
    def preprocess_dataset(self, df, text_column='content'):
        """Preprocess entire dataset"""
        print("🔧 Preprocessing naval documents...")
        
        # Apply preprocessing
        df['processed_content'] = df[text_column].apply(self.preprocess_document)
        
        # Add additional features
        df['word_count'] = df[text_column].apply(lambda x: len(str(x).split()))
        df['urgency_score'] = df[text_column].apply(self._calculate_urgency)
        df['naval_terms_count'] = df['processed_content'].apply(self._count_naval_terms)
        
        print(f"✅ Preprocessed {len(df)} documents")
        return df
    
    def _calculate_urgency(self, text):
        """Calculate urgency indicators in text"""
        urgency_keywords = ['urgent', 'critical', 'immediate', 'flash', 'emergency', 'priority']
        text_lower = str(text).lower()
        return sum(1 for keyword in urgency_keywords if keyword in text_lower)
    
    def _count_naval_terms(self, text):
        """Count naval-specific terms"""
        text_lower = str(text).lower()
        return sum(1 for term in self.naval_terms if term in text_lower)
    
    def create_tfidf_features(self, df, max_features=2000):
        """Create TF-IDF features optimized for naval documents"""
        print("📊 Creating TF-IDF features...")
        
        vectorizer = TfidfVectorizer(
            max_features=max_features,
            ngram_range=(1, 3),  # Unigrams, bigrams, and trigrams
            min_df=2,
            max_df=0.8,
            stop_words='english',
            sublinear_tf=True
        )
        
        # Fit and transform
        tfidf_matrix = vectorizer.fit_transform(df['processed_content'])
        
        print(f"✅ Created TF-IDF matrix: {tfidf_matrix.shape}")
        
        return tfidf_matrix, vectorizer

# Usage example
if __name__ == "__main__":
    # Load collected data
    df = pd.read_csv('data/raw/collected_naval_data.csv')
    
    # Initialize preprocessor
    preprocessor = NavalTextPreprocessor()
    
    # Preprocess dataset
    df_processed = preprocessor.preprocess_dataset(df)
    
    # Save processed data
    df_processed.to_csv('data/processed/preprocessed_naval_data.csv', index=False)
    print("💾 Preprocessed data saved!")
