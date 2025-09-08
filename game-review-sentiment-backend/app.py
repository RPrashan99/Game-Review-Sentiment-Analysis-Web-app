# app.py
from flask import Flask, request, jsonify
from flask_cors import CORS
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification, pipeline, AutoModelForSeq2SeqLM
import numpy as np
from datetime import datetime
import sqlite3
import json
import os
import pandas as pd

app = Flask(__name__)
CORS(app)

model = None
tokenizer = None

class BertSentimentAnalyzer:
    def __init__(self):
        self.model = None
        self.tokenizer = None
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        
    def load_model(self, model_path):
        """Load your trained BERT model"""
        try:
            if os.path.exists(model_path):
                print(f"Loading model from: {model_path}")
                self.tokenizer = AutoTokenizer.from_pretrained(model_path)
                self.model = AutoModelForSequenceClassification.from_pretrained(model_path)
            else:
                # Load pre-trained model if your model doesn't exist yet
                print("Loading pre-trained BERT model...")
                self.tokenizer = AutoTokenizer.from_pretrained('bert-base-uncased')
                self.model = AutoModelForSequenceClassification.from_pretrained(
                    'bert-base-uncased',
                    num_labels=2  # positive, negative
                )
            
            self.model.to(self.device)
            self.model.eval()
            print("✅ BERT model loaded successfully!")
            return True
            
        except Exception as e:
            print(f"❌ Error loading model: {str(e)}")
            return False
    
    def predict(self, text):
        """Predict sentiment for given text"""
        if self.model is None or self.tokenizer is None:
            return None, None
        
        try:
            inputs = self.tokenizer(
                text,
                padding=True,
                truncation=True,
                max_length=512,
                return_tensors="pt"
            )
            
            inputs = {k: v.to(self.device) for k, v in inputs.items()}
            
            with torch.no_grad():
                outputs = self.model(**inputs)
                predictions = torch.nn.functional.softmax(outputs.logits, dim=-1)
        
            confidence, predicted_class = torch.max(predictions, dim=1)
            
            sentiment = "positive" if predicted_class.item() == 1 else "negative"
            confidence_score = confidence.item()
            
            return sentiment, confidence_score
            
        except Exception as e:
            print(f"Error in prediction: {str(e)}")
            return None, None

class GameReviewSummarizer:
    def __init__(self):
        self.model = None
        self.tokenizer = None
        self.summarizer = None
        self.device = 0 if torch.cuda.is_available() else -1

    def load_model(self, model_path=None):
        """
        Load summarization model (local or pretrained).
        """
        try:
            if model_path and os.path.exists(model_path):
                print(f"Loading summarizer model from: {model_path}")
                self.model = AutoModelForSeq2SeqLM.from_pretrained(model_path)
                self.tokenizer = AutoTokenizer.from_pretrained(model_path)
            else:
                print("Loading pre-trained BART model (facebook/bart-large-cnn)...")
                self.tokenizer = AutoTokenizer.from_pretrained("facebook/bart-large-cnn")
                self.model = AutoModelForSeq2SeqLM.from_pretrained("facebook/bart-large-cnn")

            # Build pipeline
            self.summarizer = pipeline(
                "summarization",
                model=self.model,
                tokenizer=self.tokenizer,
                device=self.device
            )

            print("✅ Summarizer model loaded successfully!")
            return True

        except Exception as e:
            print(f"❌ Error loading model: {str(e)}")
            return False

    @staticmethod
    def chunk_reviews(reviews, chunk_size=20):
        """Split reviews into smaller chunks."""
        for i in range(0, len(reviews), chunk_size):
            yield reviews[i:i + chunk_size]

    def summarize_chunk(self, chunk, style="generic"):
        """Summarize a single chunk of reviews."""
        text_block = " ".join([str(r) for r in chunk if str(r).strip()]).strip()
        if not text_block:
            return ""

        if style == "aspect":
            prompt = (
                "Summarize the following game reviews by grouping into "
                "Gameplay, Story, Graphics, Performance, and Multiplayer:\n" + text_block
            )
        elif style == "proscons":
            prompt = "Summarize the following game reviews into Pros and Cons:\n" + text_block
        else:  # generic
            prompt = (
                "Summarize the following game reviews in 5 sentences. "
                "Highlight both positive and negative feedback. "
                "Focus on Gameplay, Story, Graphics, and Performance.\n" + text_block
            )

        try:
            summary = self.summarizer(prompt, max_length=80, min_length=30, do_sample=False)[0]["summary_text"]
        except Exception as e:
            print(f"Error summarizing chunk: {e}")
            summary = ""
        return summary

    def summarize_game(self, reviews, style="generic", max_reviews=1000):
        """Summarize all reviews for one game."""
        reviews = [str(r) for r in reviews if str(r).strip()]
        if not reviews:
            return "No valid reviews to summarize."

        reviews = reviews[:max_reviews]

        chunk_summaries = []
        for chunk in self.chunk_reviews(reviews, chunk_size=20):
            summary = self.summarize_chunk(chunk, style)
            if summary:
                chunk_summaries.append(summary)

        if not chunk_summaries:
            return "No summary could be generated."

        try:
            final_summary = self.summarizer(
                " ".join(chunk_summaries),
                max_length=120,
                min_length=40,
                do_sample=False
            )[0]["summary_text"]
        except Exception as e:
            print(f"Error in meta-summarization: {e}")
            final_summary = "Summary generation failed."

        return final_summary

analyzer = BertSentimentAnalyzer()
summarizer = GameReviewSummarizer()

# Database functions
def init_db():
    """Initialize SQLite database"""
    conn = sqlite3.connect('game_reviews.db')
    cursor = conn.cursor()
    
    # Create reviews table
    cursor.execute('''
        CREATE TABLE IF NOT EXISTS reviews (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            game_name TEXT,
            review_text TEXT,
            sentiment TEXT,
            confidence REAL,
            timestamp DATETIME DEFAULT CURRENT_TIMESTAMP
        )
    ''')

    cursor.execute('''
        CREATE TABLE IF NOT EXISTS summaries (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            game_name TEXT,
            summary TEXT,
            timestamp DATETIME DEFAULT CURRENT_TIMESTAMP
        )
    ''')
    
    conn.commit()
    conn.close()
    print("✅ Database initialized!")

def store_review(game_name, review_text, sentiment, confidence):
    """Store review in database for analytics"""
    try:
        conn = sqlite3.connect('game_reviews.db')
        cursor = conn.cursor()
        
        cursor.execute(
            "INSERT INTO reviews (game_name, review_text, sentiment, confidence) VALUES (?, ?, ?, ?)",
            (game_name, review_text, sentiment, confidence)
        )
        
        conn.commit()
        conn.close()
        
    except Exception as e:
        print(f"Error storing review: {e}")

def store_summary(game_name, summary):
    """Store summary in database for analytics"""
    try:
        conn = sqlite3.connect('game_reviews.db')
        cursor = conn.cursor()
        
        cursor.execute(
            "INSERT INTO summaries (game_name, summary) VALUES (?, ?)",
            (game_name, summary)
        )
        
        conn.commit()
        conn.close()
        
    except Exception as e:
        print(f"Error storing summary: {e}")

def store_csv_to_db(csv_path, db_path="game_reviews.db"):
    # Load CSV
    df = pd.read_csv(csv_path)

    # Ensure correct columns
    if not {"game_title", "summary"}.issubset(df.columns):
        raise ValueError("CSV must contain 'game_title' and 'summary' columns")

    conn = sqlite3.connect(db_path)
    cursor = conn.cursor()

    skipped = 0
    inserted = 0

    for _, row in df.iterrows():
        try:
            cursor.execute(
                "INSERT INTO summaries (game_name, summary) VALUES (?, ?)",
                (row["game_title"], row["summary"])
            )
            inserted += 1
        except sqlite3.IntegrityError:
            # Duplicate due to UNIQUE constraint
            skipped += 1

    conn.commit()
    conn.close()

    print(f"Inserted {inserted} new summaries, skipped {skipped} duplicates.")

def check_reviews_count(game_name):
    """Check number of reviews in the database"""
    try:
        conn = sqlite3.connect('game_reviews.db')
        cursor = conn.cursor()

        cursor.execute("SELECT COUNT(*) FROM reviews WHERE LOWER(game_name) LIKE ?", (f'%{game_name.lower()}%',))
        count = cursor.fetchone()[0]
        
        conn.close()
        return count
        
    except Exception as e:
        print(f"Error checking reviews count: {e}")
        return 0

# API Routes

@app.route('/api/health', methods=['GET'])
def health_check():
    """Check API and model health"""
    model_status = "loaded" if analyzer.model is not None else "not loaded"
    return jsonify({
        'status': 'healthy',
        'model_status': model_status,
        'device': str(analyzer.device),
        'timestamp': datetime.now().isoformat()
    })

@app.route('/api/predict-sentiment', methods=['POST'])
def predict_sentiment_api():
    """Predict sentiment for given text"""
    try:
        data = request.get_json()
        text = data.get('text', '').strip()
        game_name = data.get('game_name', 'Unknown')
        
        if not text:
            return jsonify({'error': 'No text provided'}), 400
        
        sentiment, confidence = analyzer.predict(text)
        
        if sentiment is None:
            return jsonify({'error': 'Model prediction failed'}), 500
        
        store_review(game_name, text, sentiment, confidence)

        response = {
            'sentiment': sentiment,
            'confidence': confidence,
            'timestamp': datetime.now().strftime('%Y-%m-%d %H:%M:%S')
        }
        
        return jsonify(response)
        
    except Exception as e:
        print(f"Error in predict_sentiment_api: {str(e)}")
        return jsonify({'error': str(e)}), 500

@app.route('/api/game-analytics/<game_name>', methods=['GET'])
def get_game_analytics(game_name):
    """Get analytics for a specific game"""
    try:
        conn = sqlite3.connect('game_reviews.db')
        cursor = conn.cursor()
        
        # Get total reviews and sentiment counts
        cursor.execute(
            "SELECT sentiment, COUNT(*) FROM reviews WHERE LOWER(game_name) LIKE ? GROUP BY sentiment",
            (f'%{game_name.lower()}%',)
        )
        sentiment_counts = dict(cursor.fetchall())
        
        if not sentiment_counts:
            conn.close()
            return jsonify({'error': 'Game not found in database'}), 404
        
        # Get recent reviews
        cursor.execute(
            "SELECT review_text, sentiment, confidence FROM reviews WHERE LOWER(game_name) LIKE ? ORDER BY timestamp DESC LIMIT 10",
            (f'%{game_name.lower()}%',)
        )
        recent_reviews = [
            {
                'text': row[0][:100] + '...' if len(row[0]) > 100 else row[0],
                'sentiment': row[1],
                'confidence': row[2]
            }
            for row in cursor.fetchall()
        ]

        if(check_reviews_count(game_name) > 10):
            summary = summarizer.summarize_game(reviews=recent_reviews)
            store_summary(game_name, summary)

        # Get summaries
        cursor.execute(
            "SELECT summary FROM summaries WHERE LOWER(game_name) LIKE ?",
            (f'%{game_name.lower()}%',)
        )
        summaries = [row[0] for row in cursor.fetchall()]

        # Get monthly data (last 6 months)
        cursor.execute("""
            SELECT 
                strftime('%m', timestamp) as month,
                sentiment,
                COUNT(*) as count
            FROM reviews 
            WHERE LOWER(game_name) LIKE ? 
                AND timestamp >= date('now', '-6 months')
            GROUP BY month, sentiment
            ORDER BY month
        """, (f'%{game_name.lower()}%',))
        
        monthly_results = cursor.fetchall()
        conn.close()
        
        # Process monthly data
        monthly_data = {}
        for row in monthly_results:
            month = int(row[0])
            sentiment = row[1]
            count = row[2]
            
            if month not in monthly_data:
                monthly_data[month] = {'positive': 0, 'negative': 0}
            monthly_data[month][sentiment] = count
        
        # Format monthly data for charts
        month_names = ['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun', 'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec']
        formatted_monthly = []
        
        current_month = datetime.now().month
        for i in range(6):  # Last 6 months
            month_num = (current_month - i - 1) % 12 + 1
            month_data = monthly_data.get(month_num, {'positive': 0, 'negative': 0})
            formatted_monthly.append({
                'month': month_names[month_num - 1],
                'positive': month_data['positive'],
                'negative': month_data['negative']
            })
        
        # Calculate totals
        total_reviews = sum(sentiment_counts.values())
        positive_count = sentiment_counts.get('positive', 0)
        negative_count = sentiment_counts.get('negative', 0)
        
        response = {
            'totalReviews': total_reviews,
            'sentiment': {
                'positive': positive_count,
                'negative': negative_count
            },
            'monthlyData': list(reversed(formatted_monthly)),
            'recentReviews': recent_reviews,
            'summaries': summaries
        }
        
        return jsonify(response)
        
    except Exception as e:
        print(f"Error in get_game_analytics: {str(e)}")
        return jsonify({'error': str(e)}), 500

@app.route('/api/test-prediction', methods=['GET'])
def test_prediction():
    """Test endpoint to verify model is working"""
    test_texts = [
        "This game is absolutely amazing! Great graphics and gameplay.",
        "Terrible game, full of bugs and disappointing gameplay.",
        "It's an okay game, not the best but playable."
    ]
    
    results = []
    for text in test_texts:
        sentiment, confidence = analyzer.predict(text)
        results.append({
            'text': text,
            'sentiment': sentiment,
            'confidence': confidence
        })
    
    return jsonify({
        'test_results': results,
        'model_status': 'working' if analyzer.model else 'not loaded'
    })

if __name__ == '__main__':
    print("🚀 Starting BERT Sentiment Analysis API...")
    
    # Initialize database
    init_db()
    DATA_PATH = os.path.join(os.path.dirname(__file__), "data/game_summaries_FBBart.csv")
    store_csv_to_db(csv_path=DATA_PATH)
    
    # Load BERT model
    MODEL_PATH = os.path.join(os.path.dirname(__file__), "model")
    model_loaded = analyzer.load_model(MODEL_PATH)

    # Load Summarization model
    MODEL_PATH_SUMMARIZER = os.path.join(os.path.dirname(__file__), "model/summarizer/facebook_bart_large/Summarizer")
    model_loaded_summarizer = summarizer.load_model(MODEL_PATH_SUMMARIZER)

    if not model_loaded and not model_loaded_summarizer:
        print("⚠️  Warning: Using pre-trained model. Replace with your trained model.")
    
    print("🌐 API will be available at: http://localhost:5000")
    print("📊 React app should connect to this API")
    print("🔗 Test the API at: http://localhost:5000/api/health")
    
    # Start Flask app
    app.run(debug=False, host='0.0.0.0', port=5000)