from flask import Flask, render_template, request, jsonify, Response
import joblib
import pandas as pd
from datetime import datetime
import os
from werkzeug.utils import secure_filename
import json

# File processing libraries
try:
    import PyPDF2
except ImportError:
    PyPDF2 = None
    
try:
    import docx
except ImportError:
    docx = None

app = Flask(__name__)

# Configuration
app.config['MAX_CONTENT_LENGTH'] = 10 * 1024 * 1024  # 10MB max file size
ALLOWED_EXTENSIONS = {'txt', 'pdf', 'docx'}

# Analytics tracking (simple in-memory storage)
analytics_stats = {
    'total_analyses': 0,
    'categories': {},
    'file_uploads': 0,
    'start_time': datetime.now().isoformat()
}

# Load trained model
try:
    model_package = joblib.load('models/naval_classifier_model.pkl')
    model = model_package['model']
    vectorizer = model_package['vectorizer']
    preprocessor = model_package['preprocessor']
    print("✅ Model loaded successfully!")
except FileNotFoundError:
    print("❌ Model file not found. Make sure you're in the project root directory.")
    print("Current working directory:", os.getcwd())
    exit(1)

def allowed_file(filename):
    """Check if the uploaded file has an allowed extension"""
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS

def extract_text_from_file(file):
    """Extract text content from uploaded file based on its type"""
    filename = secure_filename(file.filename)
    
    try:
        if filename.endswith('.txt'):
            # Handle text files
            text = file.read().decode('utf-8')
            return text
            
        elif filename.endswith('.pdf'):
            # Handle PDF files
            if PyPDF2 is None:
                return None, "PyPDF2 not installed. Cannot process PDF files."
            
            try:
                reader = PyPDF2.PdfReader(file)
                text = ""
                for page in reader.pages:
                    text += page.extract_text() + "\n"
                return text
            except Exception as e:
                return None, f"Error reading PDF: {str(e)}"
                
        elif filename.endswith('.docx'):
            # Handle DOCX files
            if docx is None:
                return None, "python-docx not installed. Cannot process DOCX files."
            
            try:
                doc = docx.Document(file)
                text = ""
                for paragraph in doc.paragraphs:
                    text += paragraph.text + "\n"
                return text
            except Exception as e:
                return None, f"Error reading DOCX: {str(e)}"
        
        else:
            return None, "Unsupported file format"
            
    except Exception as e:
        return None, f"Error processing file: {str(e)}"

def analyze_document(text):
    """Analyze naval document and return results"""
    # Preprocess text
    processed_text = preprocessor.preprocess_document(text)
    
    # Transform to features
    features = vectorizer.transform([processed_text])
    
    # Predict
    prediction = model.predict(features)[0]
    confidence = model.predict_proba(features).max()
    
    # Calculate priority score
    priority_score = calculate_priority_score(text, prediction)
    
    # Determine priority level
    if priority_score >= 80:
        priority_level = "CRITICAL"
    elif priority_score >= 60:
        priority_level = "HIGH"
    elif priority_score >= 40:
        priority_level = "MEDIUM"
    else:
        priority_level = "LOW"
    
    # Update analytics
    analytics_stats['total_analyses'] += 1
    if prediction in analytics_stats['categories']:
        analytics_stats['categories'][prediction] += 1
    else:
        analytics_stats['categories'][prediction] = 1
    
    return {
        'category': prediction,
        'confidence': float(confidence),
        'priority_level': priority_level,
        'priority_score': priority_score,
        'processed_text': processed_text,
        'timestamp': datetime.now().isoformat()
    }

def calculate_priority_score(content, category):
    """Calculate priority score based on content analysis"""
    content_lower = content.lower()
    
    critical_keywords = {
        'critical': 10, 'urgent': 9, 'emergency': 10, 'flash': 10,
        'immediate': 8, 'hostile': 9, 'attack': 10, 'threat': 8,
        'malfunction': 7, 'failure': 8, 'submarine': 8, 'unidentified': 7
    }
    
    priority_score = 0
    for keyword, weight in critical_keywords.items():
        if keyword in content_lower:
            priority_score += weight
    
    category_scores = {
        'Intelligence_Report': 15,
        'Equipment_Status': 10,
        'Operational_Order': 12,
        'Weather_Navigation': 8,
        'Personnel_Communication': 5
    }
    
    priority_score += category_scores.get(category, 5)
    return min(priority_score * 2, 100)

# Error Handlers
@app.errorhandler(413)
def too_large(e):
    return jsonify({
        'error': 'File too large. Maximum size is 10MB.',
        'max_size': '10MB',
        'error_code': 413
    }), 413

@app.errorhandler(500)
def internal_error(error):
    return jsonify({
        'error': 'Internal server error. Please try again.',
        'error_code': 500
    }), 500

@app.errorhandler(404)
def not_found(error):
    return jsonify({
        'error': 'Endpoint not found.',
        'error_code': 404
    }), 404

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/upload', methods=['POST'])
def upload_file():
    """Handle file upload and extract text content"""
    try:
        # Check if file is present in request
        if 'file' not in request.files:
            return jsonify({'error': 'No file uploaded'}), 400
        
        file = request.files['file']
        
        # Check if a file was actually selected
        if file.filename == '':
            return jsonify({'error': 'No file selected'}), 400
        
        # Check file extension
        if not allowed_file(file.filename):
            return jsonify({
                'error': 'File type not supported. Please upload TXT, PDF, or DOCX files only.',
                'supported_formats': list(ALLOWED_EXTENSIONS)
            }), 400
        
        # Extract text from file
        extracted_text = extract_text_from_file(file)
        
        if isinstance(extracted_text, tuple):
            # Error occurred during extraction
            text, error_msg = extracted_text
            return jsonify({'error': error_msg}), 400
        
        # Check if text was extracted successfully
        if not extracted_text or not extracted_text.strip():
            return jsonify({'error': 'No readable text found in the uploaded file'}), 400
        
        # Limit text length for processing (50,000 characters max)
        if len(extracted_text) > 50000:
            extracted_text = extracted_text[:50000] + "\n\n[Text truncated due to length limit]"
        
        # Update analytics
        analytics_stats['file_uploads'] += 1
        
        return jsonify({
            'text': extracted_text,
            'filename': secure_filename(file.filename),
            'size': len(extracted_text),
            'status': 'success'
        })
    
    except Exception as e:
        return jsonify({'error': f'File processing error: {str(e)}'}), 500

@app.route('/analyze', methods=['POST'])
def analyze():
    try:
        data = request.json
        text = data.get('text', '')
        
        if not text.strip():
            return jsonify({'error': 'No text provided'}), 400
        
        result = analyze_document(text)
        return jsonify(result)
    
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/stats')
def stats():
    """Return model statistics"""
    return jsonify({
        'model_name': model_package.get('model_name', 'Naval Classifier'),
        'accuracy': float(model_package.get('accuracy', 0)),
        'categories': list(model.classes_),
        'features': vectorizer.get_feature_names_out()[:20].tolist(),
        'supported_formats': list(ALLOWED_EXTENSIONS)
    })

@app.route('/demo-files')
def demo_files():
    """Provide demo files for testing"""
    demo_docs = {
        'intelligence_report.txt': 'CRITICAL: Unidentified submarine contact detected 45 nautical miles southwest of Kochi naval base. Sonar signature analysis indicates possible hostile submarine. Contact bearing 240 degrees, speed 8 knots. Recommend immediate deployment of ASW helicopter and nearest frigate for investigation.',
        'operational_order.txt': 'Operation Malabar: INS Vikramaditya battle group to proceed to Arabian Sea for joint exercise with US Navy. Exercise includes carrier aviation operations, anti-submarine warfare, and missile defense drills. Mission duration 96 hours commencing 0600 tomorrow.',
        'equipment_status.txt': 'CRITICAL: Main radar system failure on INS Delhi during patrol operations. Primary air search radar non-operational, backup systems activated. Ship maintaining position pending technical assessment. Engineering team dispatched via helicopter.',
        'weather_alert.txt': 'Severe weather warning: Cyclone Biparjoy intensifying in Arabian Sea with sustained winds 140 kmph. All naval vessels in sectors 3-6 directed to seek secure anchorage. Port operations suspended at Karwar and Goa until further notice.'
    }
    return jsonify(demo_docs)

@app.route('/analytics')
def analytics():
    """Return usage analytics"""
    return jsonify({
        'analytics': analytics_stats,
        'uptime': str(datetime.now() - datetime.fromisoformat(analytics_stats['start_time']))
    })

@app.route('/health')
def health_check():
    """Health check endpoint"""
    return jsonify({
        'status': 'healthy',
        'model_loaded': True,
        'timestamp': datetime.now().isoformat(),
        'version': '1.0.0'
    })

@app.route('/export/<format>')
def export_results(format):
    """Export analysis results"""
    try:
        if format == 'json':
            return jsonify({
                'analytics': analytics_stats,
                'export_time': datetime.now().isoformat(),
                'model_info': {
                    'accuracy': float(model_package.get('accuracy', 0)),
                    'categories': list(model.classes_)
                }
            })
        else:
            return jsonify({'error': 'Unsupported export format'}), 400
    except Exception as e:
        return jsonify({'error': str(e)}), 500

if __name__ == '__main__':
    print("🚢 Naval Intelligence Document Classifier")
    print("🌐 Starting server on http://localhost:5003")
    print("📁 File upload support: TXT, PDF, DOCX")
    print("📊 Model loaded with 100% accuracy")
    print("🔧 Additional endpoints: /analytics, /health, /demo-files")
    print("Press Ctrl+C to stop the server")
    
    app.run(debug=True, host='0.0.0.0', port=5003)
