# BABA PROJECT - Price Prediction + Sentiment Analysis
# Run this in Google Colab

# Install libraries
!pip install pymongo yfinance pandas matplotlib numpy pyspark textblob wordcloud -q
!python -m textblob.download_corpora

# Import
from pymongo import MongoClient
import yfinance as yf
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from pyspark.sql import SparkSession
from pyspark.ml.feature import VectorAssembler
from pyspark.ml.regression import LinearRegression
from pyspark.ml.evaluation import RegressionEvaluator
from textblob import TextBlob
from wordcloud import WordCloud
import re
import requests

# Start Spark
spark = SparkSession.builder.appName("BABA_Price_Prediction").getOrCreate()
print("Spark version:", spark.version)

# Connect to MongoDB (using my cloud database)
CONNECTION_STRING = "mongodb+srv://ayashmalika:Malika25@cluster0.lbihlku.mongodb.net/"
client = MongoClient(CONNECTION_STRING)
db = client["baba_project"]
price_collection = db["prices"]
print("Connected to MongoDB")

# Get stock data from Yahoo Finance
print("\nDownloading BABA stock data...")
baba = yf.download("BABA", period="60d", interval="1h")
print("Downloaded", len(baba), "records")

# Save to MongoDB (clear old data first)
price_collection.delete_many({})

for idx, row in baba.iterrows():
    doc = {
        "datetime": str(idx),
        "open": float(row["Open"]),
        "high": float(row["High"]),
        "low": float(row["Low"]),
        "close": float(row["Close"]),
        "volume": int(row["Volume"])
    }
    price_collection.insert_one(doc)

print("Saved to MongoDB:", price_collection.count_documents({}), "records")

# Load data back from MongoDB
prices = list(price_collection.find({}))
df = pd.DataFrame(prices)

if '_id' in df.columns:
    df = df.drop('_id', axis=1)

df = df.sort_values('datetime')
df['close'] = pd.to_numeric(df['close'])

print("Loaded", len(df), "records")

# ============================================
# PART 1: PRICE PREDICTION
# ============================================
print("\n" + "="*50)
print("PART 1: PRICE PREDICTION")
print("="*50)

# Graph 1 - price over time
plt.figure(figsize=(12, 5))
plt.plot(range(len(df)), df['close'], color='green', linewidth=2)
plt.xlabel('Time (Hours)')
plt.ylabel('Price (USD)')
plt.title('BABA Stock Price Over Time')
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig('1_price_over_time.png', dpi=150)
plt.show()
print("Saved: 1_price_over_time.png")

# Daily prices graph
df_daily = df.iloc[::24].copy()
if len(df_daily) > 0:
    df_daily['clean_date'] = df_daily['datetime'].astype(str).str[:10]
    plt.figure(figsize=(12, 5))
    plt.plot(df_daily['clean_date'], df_daily['close'], color='green', linewidth=2, marker='o')
    plt.xlabel('Date')
    plt.ylabel('Price (USD)')
    plt.title('BABA Stock Price (Daily)')
    plt.xticks(rotation=45)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig('1b_price_over_time_daily.png', dpi=150)
    plt.show()
    print("Saved: 1b_price_over_time_daily.png")

# Prepare data for prediction
print("\nRunning prediction...")
df['prev_close'] = df['close'].shift(1)
df = df.dropna()

# Convert to Spark
df_spark = spark.createDataFrame(df[['prev_close', 'close']])

# Set up features
assembler = VectorAssembler(inputCols=['prev_close'], outputCol='features')
df_spark = assembler.transform(df_spark)

# Split into train/test
train, test = df_spark.randomSplit([0.8, 0.2], seed=42)

# Train the model
lr = LinearRegression(featuresCol='features', labelCol='close')
model = lr.fit(train)

print(f"Beta (coefficient): {model.coefficients[0]:.4f}")
print(f"Alpha (intercept): {model.intercept:.4f}")

# Make predictions
predictions = model.transform(test)

# Calculate error
evaluator = RegressionEvaluator(labelCol='close', predictionCol='prediction', metricName='mae')
mae = evaluator.evaluate(predictions)

# Get results for graphs
results = predictions.select('close', 'prediction').collect()
y_test = [row['close'] for row in results]
y_pred = [row['prediction'] for row in results]

print("\nRESULTS:")
print("Mean Absolute Error: $" + str(round(mae, 2)))

# Directional accuracy (up/down)
actual_dir = np.diff(y_test) > 0
pred_dir = np.diff(y_pred) > 0
min_len = min(len(actual_dir), len(pred_dir))
dir_acc = np.mean(actual_dir[:min_len] == pred_dir[:min_len]) * 100
print("Directional Accuracy:", round(dir_acc, 1), "%")

# Graph 2 - actual vs predicted
plt.figure(figsize=(12, 6))
plt.plot(range(len(y_test)), y_test, label='Actual', color='blue', marker='o', linewidth=2, markersize=4)
plt.plot(range(len(y_pred)), y_pred, label='Predicted', color='red', marker='x', linestyle='--', linewidth=2, markersize=4)
plt.xlabel('Time Period (Hours)')
plt.ylabel('Price (USD)')
plt.title('Actual vs Predicted Price')
plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig('2_actual_vs_predicted.png', dpi=150)
plt.show()
print("Saved: 2_actual_vs_predicted.png")

# Graph 3 - errors
errors = [y_test[i] - y_pred[i] for i in range(len(y_test))]
plt.figure(figsize=(12, 5))
plt.plot(range(len(errors)), errors, color='red', linewidth=1, marker='o', markersize=3)
plt.axhline(y=0, color='black', linestyle='-', linewidth=0.5)
plt.xlabel('Time Period (Hours)')
plt.ylabel('Error (USD)')
plt.title('Prediction Errors')
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig('3_prediction_errors.png', dpi=150)
plt.show()
print("Saved: 3_prediction_errors.png")

# Graph 4 - error distribution
plt.figure(figsize=(10, 5))
plt.hist(errors, bins=20, color='skyblue', edgecolor='black')
plt.xlabel('Error (USD)')
plt.ylabel('Frequency')
plt.title('Distribution of Prediction Errors')
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig('4_error_distribution.png', dpi=150)
plt.show()
print("Saved: 4_error_distribution.png")

# ============================================
# PART 2: SENTIMENT ANALYSIS
# ============================================
print("\n" + "="*50)
print("PART 2: SENTIMENT ANALYSIS")
print("="*50)

# My NewsAPI key (got from newsapi.org)
NEWSAPI_KEY = "00791c01eeef450385da0d326f0f3ecb"

# Get news headlines
print("\nGetting news headlines about BABA...")
url = f"https://newsapi.org/v2/everything?q=Alibaba%20OR%20BABA&language=en&sortBy=relevancy&pageSize=50&apiKey={NEWSAPI_KEY}"
response = requests.get(url)
data = response.json()

if response.status_code != 200:
    print("Error getting news, status code:", response.status_code)

articles = data.get("articles", [])
news_headlines = []

for article in articles:
    title = article.get("title", "")
    description = article.get("description", "")
    if title:
        full_text = title
        if description:
            full_text = full_text + ". " + description
        news_headlines.append(full_text[:500])

print("Collected", len(news_headlines), "headlines")
print("Total articles found:", data.get('totalResults', 0))

if news_headlines:
    print("\nSample:", news_headlines[0][:150], "...")

# Clean text function
def clean_text(text):
    text = re.sub(r'[^a-zA-Z\s]', '', text)
    text = text.lower().strip()
    return text

# Run sentiment analysis
print("\nRunning sentiment analysis...")

sentiment_results = []
for text in news_headlines:
    blob = TextBlob(text)
    polarity = blob.sentiment.polarity

    if polarity > 0.1:
        sentiment = "Positive"
    elif polarity < -0.1:
        sentiment = "Negative"
    else:
        sentiment = "Neutral"

    sentiment_results.append({
        "text": text[:100] + "..." if len(text) > 100 else text,
        "sentiment": sentiment,
        "polarity": round(polarity, 3)
    })

sentiment_df = pd.DataFrame(sentiment_results)

print("\nFirst 10 results:")
print(sentiment_df[['text', 'sentiment', 'polarity']].head(10))

# Graph 5 - pie chart
sentiment_counts = sentiment_df['sentiment'].value_counts()
colors = {'Positive': '#2ecc71', 'Neutral': '#95a5a6', 'Negative': '#e74c3c'}

plt.figure(figsize=(8, 8))
plt.pie(sentiment_counts.values, labels=sentiment_counts.index,
        colors=[colors[s] for s in sentiment_counts.index],
        autopct='%1.1f%%', startangle=90)
plt.title('Sentiment Distribution of News Headlines')
plt.savefig('5_sentiment_pie_chart.png', dpi=150)
plt.show()
print("Saved: 5_sentiment_pie_chart.png")

# Graph 6 - bar chart
plt.figure(figsize=(8, 6))
bars = plt.bar(sentiment_counts.index, sentiment_counts.values,
               color=[colors[s] for s in sentiment_counts.index])
plt.xlabel('Sentiment')
plt.ylabel('Number of Headlines')
plt.title('Sentiment Analysis Results')
for bar, count in zip(bars, sentiment_counts.values):
    plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.5, str(count), ha='center')
plt.grid(True, alpha=0.3, axis='y')
plt.tight_layout()
plt.savefig('6_sentiment_bar_chart.png', dpi=150)
plt.show()
print("Saved: 6_sentiment_bar_chart.png")

# Graph 7 - polarity scores
plt.figure(figsize=(12, 5))
colors_polarity = ['green' if p > 0 else 'red' if p < 0 else 'gray' for p in sentiment_df['polarity']]
plt.bar(range(len(sentiment_df)), sentiment_df['polarity'], color=colors_polarity)
plt.axhline(y=0, color='black', linestyle='-', linewidth=0.5)
plt.xlabel('News Headline (by index)')
plt.ylabel('Polarity Score')
plt.title('Polarity Scores for Each Headline')
plt.grid(True, alpha=0.3, axis='y')
plt.tight_layout()
plt.savefig('7_polarity_scores.png', dpi=150)
plt.show()
print("Saved: 7_polarity_scores.png")

# Graph 8 - word cloud (fixed - KEEP alibaba and baba)
print("\nGenerating word cloud...")

def clean_for_wordcloud(text):
    # remove special characters and numbers
    text = re.sub(r'[^a-zA-Z\s]', '', text)
    text = text.lower().strip()

    # common words to remove (stop words only - NOT company names)
    stop_words = {'the', 'and', 'for', 'this', 'that', 'with', 'from', 'have', 'are', 'was',
                  'were', 'you', 'your', 'but', 'not', 'can', 'all', 'its', 'will', 'has',
                  'been', 'they', 'their', 'there', 'what', 'when', 'where', 'who', 'which',
                  'why', 'how', 'about', 'into', 'through', 'during', 'before', 'after',
                  'above', 'below', 'between', 'under', 'over', 'again', 'further', 'then',
                  'once', 'here', 'there', 'them', 'than', 'now', 'just', 'very', 'each',
                  'any', 'some', 'such', 'only', 'own', 'same', 'so', 'too', 've', 're', 'll', 'm',
                  'also', 'may', 'one', 'two', 'three', 'get', 'said', 'says', 'via', 'new',
                  'after', 'time', 'year', 'years', 'first', 'last', 'day', 'week', 'month',
                  'could', 'would', 'should', 'make', 'made', 'take', 'taken', 'see', 'seen',
                  'come', 'came', 'going', 'went'}

    words = text.split()
    # Keep words longer than 3 letters AND not in stop words
    # BUT keep 'baba' (4 letters) and 'alibaba' (7 letters) - they pass the length check anyway
    filtered = [w for w in words if w not in stop_words and len(w) > 3]
    return " ".join(filtered)

# Clean all headlines
cleaned_headlines = []
for headline in news_headlines:
    cleaned = clean_for_wordcloud(headline)
    if cleaned:
        cleaned_headlines.append(cleaned)

# Combine text
all_text = " ".join(cleaned_headlines)

if all_text.strip():
    wordcloud = WordCloud(width=800, height=400, background_color='white',
                         max_words=40, colormap='viridis').generate(all_text)

    plt.figure(figsize=(10, 5))
    plt.imshow(wordcloud, interpolation='bilinear')
    plt.axis('off')
    plt.title('Word Cloud from News Headlines about BABA', fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.savefig('8_wordcloud.png', dpi=150)
    plt.show()
    print("Saved: 8_wordcloud.png")
else:
    print("No valid text for word cloud")

# Summary
print("\n" + "="*50)
print("SUMMARY")
print("="*50)
print("Total headlines analyzed:", len(sentiment_df))
pos = len(sentiment_df[sentiment_df['sentiment'] == 'Positive'])
neu = len(sentiment_df[sentiment_df['sentiment'] == 'Neutral'])
neg = len(sentiment_df[sentiment_df['sentiment'] == 'Negative'])
print("Positive:", pos, "(" + str(round(pos/len(sentiment_df)*100, 1)) + "%)")
print("Neutral:", neu, "(" + str(round(neu/len(sentiment_df)*100, 1)) + "%)")
print("Negative:", neg, "(" + str(round(neg/len(sentiment_df)*100, 1)) + "%)")

# Stop Spark
spark.stop()
print("\nSpark stopped")
print("Done!")
