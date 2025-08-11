import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, GridSearchCV, cross_val_score
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import SVC
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, accuracy_score, confusion_matrix
import pickle
import joblib
from preprocessing import NavalTextPreprocessor

class NavalModelTrainer:
    def __init__(self):
        self.models = {}
        self.best_model = None
        self.best_score = 0
        self.vectorizer = None
        self.preprocessor = NavalTextPreprocessor()
    
    def load_and_prepare_data(self):
        """Load and prepare training data"""
        print("📂 Loading training data...")
        
        # Load processed data
        df = pd.read_csv('data/processed/preprocessed_naval_data.csv')
        
        # Ensure we have enough samples per category
        print(f"📊 Category distribution:")
        print(df['category'].value_counts())
        
        # Filter categories with sufficient samples
        min_samples = 10
        category_counts = df['category'].value_counts()
        valid_categories = category_counts[category_counts >= min_samples].index
        df = df[df['category'].isin(valid_categories)]
        
        print(f"✅ Using {len(df)} documents from {len(valid_categories)} categories")
        
        return df
    
    def train_multiple_models(self, X_train, X_test, y_train, y_test):
        """Train and compare multiple models"""
        print("🏋️ Training multiple classification models...")
        
        # Define models with hyperparameters
        model_configs = {
            'Multinomial_NB': {
                'model': MultinomialNB(),
                'params': {'alpha': [0.1, 0.5, 1.0, 2.0]}
            },
            'Random_Forest': {
                'model': RandomForestClassifier(random_state=42),
                'params': {
                    'n_estimators': [100, 200],
                    'max_depth': [10, 20, None],
                    'min_samples_split': [2, 5]
                }
            },
            'Logistic_Regression': {
                'model': LogisticRegression(random_state=42, max_iter=1000),
                'params': {
                    'C': [0.1, 1.0, 10.0],
                    'penalty': ['l1', 'l2'],
                    'solver': ['liblinear']
                }
            },
            'SVM': {
                'model': SVC(random_state=42, probability=True),
                'params': {
                    'C': [0.1, 1.0, 10.0],
                    'kernel': ['linear', 'rbf'],
                    'gamma': ['scale', 'auto']
                }
            }
        }
        
        results = {}
        
        for name, config in model_configs.items():
            print(f"\n🔄 Training {name}...")
            
            # Grid search for best parameters
            grid_search = GridSearchCV(
                config['model'], 
                config['params'], 
                cv=3, 
                scoring='accuracy',
                n_jobs=-1
            )
            
            grid_search.fit(X_train, y_train)
            
            # Get best model
            best_model = grid_search.best_estimator_
            
            # Make predictions
            y_pred = best_model.predict(X_test)
            accuracy = accuracy_score(y_test, y_pred)
            
            # Cross-validation score
            cv_scores = cross_val_score(best_model, X_train, y_train, cv=5)
            
            results[name] = {
                'model': best_model,
                'accuracy': accuracy,
                'cv_mean': cv_scores.mean(),
                'cv_std': cv_scores.std(),
                'best_params': grid_search.best_params_,
                'predictions': y_pred
            }
            
            print(f"✅ {name} - Accuracy: {accuracy:.3f}, CV: {cv_scores.mean():.3f} ± {cv_scores.std():.3f}")
        
        return results
    
    def evaluate_model(self, model, X_test, y_test, model_name):
        """Detailed model evaluation"""
        print(f"\n📊 Detailed evaluation for {model_name}:")
        
        y_pred = model.predict(X_test)
        accuracy = accuracy_score(y_test, y_pred)
        
        print(f"Accuracy: {accuracy:.3f}")
        print("\nClassification Report:")
        print(classification_report(y_test, y_pred, zero_division=0))
        
        return accuracy
    
    def save_best_model(self, results, vectorizer):
        """Save the best performing model"""
        # Find best model
        best_model_name = max(results.keys(), key=lambda x: results[x]['accuracy'])
        best_model = results[best_model_name]['model']
        best_accuracy = results[best_model_name]['accuracy']
        
        print(f"\n🏆 Best Model: {best_model_name} (Accuracy: {best_accuracy:.3f})")
        
        # Save model and vectorizer
        model_package = {
            'model': best_model,
            'vectorizer': vectorizer,
            'model_name': best_model_name,
            'accuracy': best_accuracy,
            'results': results,
            'preprocessor': self.preprocessor
        }
        
        # Save using joblib for sklearn models
        joblib.dump(model_package, 'models/naval_classifier_model.joblib')
        
        # Also save as pickle for compatibility
        with open('models/naval_classifier_model.pkl', 'wb') as f:
            pickle.dump(model_package, f)
        
        print("💾 Model saved successfully!")
        
        return best_model, best_model_name
    
    def train_complete_pipeline(self):
        """Complete training pipeline"""
        print("🚀 Starting complete model training pipeline...")
        
        # Load data
        df = self.load_and_prepare_data()
        
        # Create TF-IDF features
        X_tfidf, vectorizer = self.preprocessor.create_tfidf_features(df)
        y = df['category']
        
        # Split data
        X_train, X_test, y_train, y_test = train_test_split(
            X_tfidf, y, test_size=0.2, random_state=42, stratify=y
        )
        
        print(f"📊 Training set: {X_train.shape[0]} samples")
        print(f"📊 Test set: {X_test.shape[0]} samples")
        
        # Train models
        results = self.train_multiple_models(X_train, X_test, y_train, y_test)
        
        # Save best model
        best_model, best_name = self.save_best_model(results, vectorizer)
        
        # Final evaluation
        self.evaluate_model(best_model, X_test, y_test, best_name)
        
        print("\n🎉 Training pipeline completed successfully!")
        
        return best_model, vectorizer, results

# Usage
if __name__ == "__main__":
    trainer = NavalModelTrainer()
    model, vectorizer, results = trainer.train_complete_pipeline()
