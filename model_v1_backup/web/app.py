from flask import Flask, render_template, request, redirect, url_for, flash, jsonify
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
import os
import logging
from datetime import datetime, timedelta
from math import ceil
import json

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = Flask(__name__)
app.secret_key = 'your-secret-key-here'  # Change this in production

# ---------- Config ----------
CSV_PATH = "Ontology & Web Output/hybrid_lstm_predictions.csv"  # Fixed path
ROWS_PER_PAGE = 20  # Increased from 15
MAX_PAGES = 5  # Increased from 3
CACHE_DURATION = 300  # 5 minutes cache for charts

# ---------- Data Management ----------
class DataManager:
    def __init__(self, csv_path):
        self.csv_path = csv_path
        self.df = None
        self.last_loaded = None
        self.chart_cache = {}
        self.chart_cache_times = {}
    
    def load_data(self, force_reload=False):
        """Load data with caching and error handling"""
        try:
            # Check if we need to reload
            if (self.df is None or force_reload or 
                self.last_loaded is None or 
                (datetime.now() - self.last_loaded).seconds > 300):  # 5 min cache
                
                if not os.path.exists(self.csv_path):
                    logger.error(f"CSV file not found: {self.csv_path}")
                    return None
                
                self.df = pd.read_csv(self.csv_path)
                self._normalize_data()
                self.last_loaded = datetime.now()
                logger.info(f"Data loaded successfully: {len(self.df)} rows")
            
            return self.df
        except Exception as e:
            logger.error(f"Error loading data: {str(e)}")
            return None
    
    def _normalize_data(self):
        """Normalize and clean the data"""
        if self.df is None:
            return
        
        # Handle date column
        if "date" in self.df.columns:
            self.df["date"] = pd.to_datetime(self.df["date"], errors="coerce")
        
        # Handle categorical columns
        for col in ["predicted_label", "Language", "vader_sentiment", "title"]:
            if col in self.df.columns:
                self.df[col] = self.df[col].astype(str)
        
        # Clean up NaN values
        self.df = self.df.replace(["", "nan", "None", "null"], np.nan)
    
    def get_filtered_data(self, start_date=None, end_date=None, sentiment=None):
        """Get filtered data based on criteria"""
        df = self.load_data()
        if df is None:
            return None
        
        filtered = df.copy()
        
        # Apply date filters
        if start_date:
            try:
                start_dt = pd.to_datetime(start_date)
                filtered = filtered[filtered["date"] >= start_dt]
            except:
                pass
        
        if end_date:
            try:
                end_dt = pd.to_datetime(end_date)
                filtered = filtered[filtered["date"] <= end_dt]
            except:
                pass
        
        # Apply sentiment filter
        if sentiment and sentiment.lower() != "all":
            if sentiment.lower() == "fake":
                filtered = filtered[filtered["predicted_label"] == "0"]
            elif sentiment.lower() == "real":
                filtered = filtered[filtered["predicted_label"] == "1"]
        
        return filtered
    
    def get_paginated_data(self, filtered_df, page, rows_per_page):
        """Get paginated data"""
        if filtered_df is None or len(filtered_df) == 0:
            return [], 1, 0
        
        total_rows = len(filtered_df)
        total_pages = max(1, min(MAX_PAGES, ceil(total_rows / rows_per_page)))
        page = min(max(1, page), total_pages)
        
        start_idx = (page - 1) * rows_per_page
        end_idx = start_idx + rows_per_page
        
        page_data = filtered_df.iloc[start_idx:end_idx].copy()
        
        return page_data, page, total_pages

# Initialize data manager
data_manager = DataManager(CSV_PATH)

# ---------- Chart Generation ----------
class ChartGenerator:
    def __init__(self, static_dir="static"):
        self.static_dir = static_dir
        self.ensure_static_dir()
    
    def ensure_static_dir(self):
        """Ensure static directory exists"""
        if not os.path.exists(self.static_dir):
            os.makedirs(self.static_dir)
    
    def generate_charts(self, df_filtered, force_regenerate=False):
        """Generate charts with caching"""
        try:
            # Check cache
            cache_key = self._get_cache_key(df_filtered) if df_filtered is not None else "no_data"
            if not force_regenerate and cache_key in data_manager.chart_cache:
                cache_time = data_manager.chart_cache_times.get(cache_key)
                if cache_time and (datetime.now() - cache_time).seconds < CACHE_DURATION:
                    logger.info("Using cached charts")
                    return True
            
            if df_filtered is None or len(df_filtered) == 0:
                logger.warning("No data available for charts, generating empty charts")
                return self._generate_empty_charts()
            
            # Generate charts
            self._generate_fake_real_chart(df_filtered)
            self._generate_language_chart(df_filtered)
            self._generate_sentiment_chart(df_filtered)
            
            # Update cache
            data_manager.chart_cache[cache_key] = True
            data_manager.chart_cache_times[cache_key] = datetime.now()
            
            logger.info("Charts generated successfully")
            return True
        except Exception as e:
            logger.error(f"Error generating charts: {str(e)}")
            # Fallback to empty charts on error
            return self._generate_empty_charts()
    
    def _get_cache_key(self, df):
        """Generate cache key based on data characteristics"""
        return f"{len(df)}_{df.get('predicted_label', pd.Series()).nunique()}_{df.get('Language', pd.Series()).nunique()}"
    
    def _generate_fake_real_chart(self, df):
        """Generate fake vs real distribution chart"""
        labels = df.get("predicted_label", pd.Series())
        if labels.empty:
            counts = pd.Series({"No Data": 1})
        else:
            counts = labels.replace({"1": "Real", "0": "Fake"}).value_counts()
            if counts.empty:
                counts = pd.Series({"No Data": 1})

        plt.figure(figsize=(6, 6))
        # Theme-aligned colors
        color_map = {"Real": "#2ECC71", "Fake": "#E74C3C", "No Data": "#22303C"}
        colors = [color_map.get(lbl, "#22303C") for lbl in counts.index]
        plt.pie(
            counts.values,
            labels=counts.index,
            autopct='%1.1f%%',
            startangle=90,
            colors=colors,
            textprops={"weight": "bold"}
        )
        plt.title('Fake vs Real Distribution', fontsize=14, fontweight='bold')
        plt.axis('equal')
        plt.tight_layout()
        plt.savefig(f"{self.static_dir}/pie_overall.png", dpi=150, bbox_inches='tight')
        plt.close()
    
    def _generate_language_chart(self, df):
        """Generate language distribution chart"""
        lang_col = df.get("Language", pd.Series())
        if lang_col.empty:
            counts = pd.Series({"Unknown": 1})
        else:
            counts = lang_col.str.title().value_counts()
            if counts.empty:
                counts = pd.Series({"No Data": 1})

        plt.figure(figsize=(6, 6))
        # Use provided theme palette (cycled as needed)
        theme_palette = [
            "#1ABC9C",  # Aqua
            "#16A085",  # Turquoise Blue
            "#F1C40F",  # Bright Yellow
            "#F39C12",  # Sunflower
            "#E67E22",  # Coral Orange
            "#E74C3C",  # Bright Red
            "#E84393",  # Vivid Pink
            "#9B59B6",  # Amethyst Purple
            "#2980B9",  # Royal Blue
        ]
        repeats = int(np.ceil(len(counts) / len(theme_palette))) if len(counts) > 0 else 1
        colors = (theme_palette * repeats)[:len(counts)]
        plt.pie(
            counts.values,
            labels=counts.index,
            autopct='%1.1f%%',
            startangle=90,
            colors=colors,
            textprops={"weight": "bold"}
        )
        plt.title('Language Distribution', fontsize=14, fontweight='bold')
        plt.axis('equal')
        plt.tight_layout()
        plt.savefig(f"{self.static_dir}/pie_language.png", dpi=150, bbox_inches='tight')
        plt.close()
    
    def _generate_sentiment_chart(self, df):
        """Generate sentiment analysis chart"""
        sentiment_col = df.get("vader_sentiment", pd.Series())
        if sentiment_col.empty:
            buckets = pd.Series({"Unknown": 1})
        else:
            buckets = self._sentiment_bucket(sentiment_col).value_counts()
            if buckets.empty:
                buckets = pd.Series({"No Data": 1})

        plt.figure(figsize=(6, 6))
        # Theme-aligned mapping for sentiment buckets
        color_map = {
            "Positive": "#2ECC71",  # Mint Green
            "Neutral": "#F1C40F",  # Bright Yellow
            "Negative": "#E74C3C",  # Bright Red
            "Unknown": "#22303C",  # Slate Blue background tone
            "No Data": "#22303C",
        }
        colors = [color_map.get(lbl, "#22303C") for lbl in buckets.index]
        plt.pie(
            buckets.values,
            labels=buckets.index,
            autopct='%1.1f%%',
            startangle=90,
            colors=colors,
            textprops={"weight": "bold"}
        )
        plt.title('Sentiment Analysis (VADER)', fontsize=14, fontweight='bold')
        plt.axis('equal')
        plt.tight_layout()
        plt.savefig(f"{self.static_dir}/pie_sentiment.png", dpi=150, bbox_inches='tight')
        plt.close()
    
    def _sentiment_bucket(self, series):
        """Map VADER sentiment scores to buckets"""
        def to_bucket(x):
            try:
                v = float(x)
                if v >= 0.05:
                    return "Positive"
                elif v <= -0.05:
                    return "Negative"
                else:
                    return "Neutral"
            except:
                return "Unknown"
        return series.fillna("").astype(str).apply(to_bucket)
    
    def _generate_empty_charts(self):
        """Generate placeholder charts when no data"""
        try:
            for chart_name in ['pie_overall', 'pie_language', 'pie_sentiment']:
                plt.figure(figsize=(6, 6))
                plt.pie([1], labels=['No Data Available'], autopct='%1.1f%%', 
                       colors=['#6c757d'], textprops={'color': 'white', 'weight': 'bold'})
                plt.title('No Data Available', fontsize=14, fontweight='bold', color='white')
                plt.axis('equal')
                plt.tight_layout()
                plt.savefig(f"{self.static_dir}/{chart_name}.png", dpi=150, bbox_inches='tight', 
                           facecolor='#152238', edgecolor='none')
                plt.close()
            logger.info("Empty charts generated successfully")
            return True
        except Exception as e:
            logger.error(f"Error generating empty charts: {str(e)}")
            return False

# Initialize chart generator to save images into Flask's static folder
chart_generator = ChartGenerator(static_dir=app.static_folder)

# ---------- Routes ----------
@app.route("/")
def home():
    """Home page"""
    return render_template("index.html")

@app.route("/data", methods=["GET", "POST"])
def data_page():
    """Data exploration page with filters and pagination"""
    try:
        # Handle form submission
        if request.method == "POST":
            start_date = request.form.get("start_date", "")
            end_date = request.form.get("end_date", "")
            sentiment = request.form.get("sentiment", "all")
            return redirect(url_for("data_page", start_date=start_date, end_date=end_date, sentiment=sentiment, page=1))
        
        # Get query parameters
        start_date = request.args.get("start_date", "")
        end_date = request.args.get("end_date", "")
        sentiment = request.args.get("sentiment", "all")
        page = max(1, int(request.args.get("page", 1)))
        
        # Get filtered data
        filtered_data = data_manager.get_filtered_data(start_date, end_date, sentiment)
        if filtered_data is None:
            flash("Error loading data. Please check if the CSV file exists.", "error")
            return render_template("data.html", rows=[], columns=[], page=1, total_pages=1, 
                                start_date=start_date, end_date=end_date, sentiment=sentiment)
        
        # Get paginated data
        page_data, current_page, total_pages = data_manager.get_paginated_data(filtered_data, page, ROWS_PER_PAGE)
        
        # Define columns to display
        columns = [c for c in [
            "title", "date", "predicted_label", "Language",
            "textblob_polarity", "textblob_subjectivity", "vader_sentiment", "score_probability"
        ] if c in page_data.columns]
        
        # Convert to table format
        table_rows = page_data[columns].fillna("").to_dict(orient="records")
        
        return render_template(
            "data.html",
            rows=table_rows,
            columns=columns,
            page=current_page,
            total_pages=total_pages,
            start_date=start_date,
            end_date=end_date,
            sentiment=sentiment
        )
    
    except Exception as e:
        logger.error(f"Error in data page: {str(e)}")
        flash("An error occurred while loading the data page.", "error")
        return render_template("data.html", rows=[], columns=[], page=1, total_pages=1, 
                            start_date="", end_date="", sentiment="all")

@app.route("/charts", methods=["GET", "POST"])
def charts_page():
    """Charts visualization page"""
    try:
        # Always use all available data for charts (no filters)
        df_all = data_manager.load_data()

        # Generate charts using the entire dataset
        if df_all is not None and len(df_all) > 0:
            chart_generator.generate_charts(df_all)
        else:
            chart_generator.generate_charts(None)  # Generate empty charts

        return render_template("charts.html")
    
    except Exception as e:
        logger.error(f"Error in charts page: {str(e)}")
        flash("An error occurred while generating charts.", "error")
        return render_template("charts.html")

@app.route("/faqs")
def faqs_page():
    """FAQs page"""
    return render_template("faqs.html")

@app.route("/api/stats")
def api_stats():
    """API endpoint for basic statistics"""
    try:
        df = data_manager.load_data()
        if df is None:
            return jsonify({"error": "Data not available"}), 500
        
        stats = {
            "total_articles": len(df),
            "fake_count": len(df[df.get("predicted_label", "") == "0"]),
            "real_count": len(df[df.get("predicted_label", "") == "1"]),
            "languages": df.get("Language", pd.Series()).value_counts().to_dict() if "Language" in df.columns else {},
            "last_updated": data_manager.last_loaded.isoformat() if data_manager.last_loaded else None
        }
        
        return jsonify(stats)
    
    except Exception as e:
        logger.error(f"Error in API stats: {str(e)}")
        return jsonify({"error": "Internal server error"}), 500

@app.route("/debug")
def debug_info():
    """Debug information for troubleshooting"""
    try:
        debug_info = {
            "csv_path": CSV_PATH,
            "csv_exists": os.path.exists(CSV_PATH),
            "csv_absolute_path": os.path.abspath(CSV_PATH),
            "current_directory": os.getcwd(),
            "data_loaded": data_manager.df is not None,
            "data_rows": len(data_manager.df) if data_manager.df is not None else 0,
            "last_loaded": data_manager.last_loaded.isoformat() if data_manager.last_loaded else None,
            "static_dir_exists": os.path.exists("static"),
            "static_dir_path": os.path.abspath("static")
        }
        return jsonify(debug_info)
    except Exception as e:
        return jsonify({"error": str(e)}), 500

@app.route("/force-charts")
def force_charts():
    """Force regenerate charts for debugging"""
    try:
        # Force regenerate charts using the full dataset
        df_all = data_manager.load_data(force_reload=True)
        success = chart_generator.generate_charts(df_all if df_all is not None and len(df_all) > 0 else None, force_regenerate=True)
        return jsonify({"success": success, "message": "Charts regenerated"})
    except Exception as e:
        return jsonify({"error": str(e)}), 500

@app.route("/test-charts")
def test_charts():
    """Test route to generate basic charts"""
    try:
        # Create some sample data for testing
        import numpy as np
        
        # Generate fake vs real chart
        plt.figure(figsize=(6, 6))
        labels = ['Real', 'Fake']
        sizes = [70, 30]
        colors = ['#28a745', '#dc3545']
        plt.pie(sizes, labels=labels, autopct='%1.1f%%', colors=colors, startangle=90)
        plt.title('Fake vs Real Distribution', fontsize=14, fontweight='bold', color='white')
        plt.axis('equal')
        plt.tight_layout()
        plt.savefig("static/pie_overall.png", dpi=150, bbox_inches='tight', 
                   facecolor='#152238', edgecolor='none')
        plt.close()
        
        # Generate language chart
        plt.figure(figsize=(6, 6))
        labels = ['English', 'Hindi', 'Gujarati', 'Marathi', 'Telugu']
        sizes = [50, 20, 15, 10, 5]
        colors = plt.cm.Set3(np.linspace(0, 1, len(labels)))
        plt.pie(sizes, labels=labels, autopct='%1.1f%%', colors=colors, startangle=90)
        plt.title('Language Distribution', fontsize=14, fontweight='bold', color='white')
        plt.axis('equal')
        plt.tight_layout()
        plt.savefig("static/pie_language.png", dpi=150, bbox_inches='tight', 
                   facecolor='#152238', edgecolor='none')
        plt.close()
        
        # Generate sentiment chart
        plt.figure(figsize=(6, 6))
        labels = ['Positive', 'Neutral', 'Negative']
        sizes = [40, 35, 25]
        colors = ['#28a745', '#ffc107', '#dc3545']
        plt.pie(sizes, labels=labels, autopct='%1.1f%%', colors=colors, startangle=90)
        plt.title('Sentiment Analysis (VADER)', fontsize=14, fontweight='bold', color='white')
        plt.axis('equal')
        plt.tight_layout()
        plt.savefig("static/pie_sentiment.png", dpi=150, bbox_inches='tight', 
                   facecolor='#152238', edgecolor='none')
        plt.close()
        
        return jsonify({"success": True, "message": "Test charts generated successfully"})
    except Exception as e:
        return jsonify({"error": str(e)}), 500

@app.errorhandler(404)
def not_found_error(error):
    """Handle 404 errors"""
    return render_template("404.html"), 404

@app.errorhandler(500)
def internal_error(error):
    """Handle 500 errors"""
    return render_template("500.html"), 500

if __name__ == "__main__":
    # Ensure static directory exists
    if not os.path.exists("static"):
        os.makedirs("static")
    
    # Load initial data
    data_manager.load_data()
    
    app.run(debug=True, host='0.0.0.0', port=5000)
