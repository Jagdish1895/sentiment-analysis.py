import matplotlib.pyplot as plt
import pandas as pd
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

# Initialize VADER
analyzer = SentimentIntensityAnalyzer()

# Sample data
data = {
    "feedback": [
        "I love this product, it is amazing!",
        "This is the worst service ever, very disappointed.",
        "It is okay, nothing special.",
        "Great quality and fast delivery.",
        "I hate waiting so long, terrible experience.",
    ]
}

df = pd.DataFrame(data)


# Function to get sentiment score
def get_sentiment(text):
  scores = analyzer.polarity_scores(text)
  return scores["compound"]


df["sentiment_score"] = df["feedback"].apply(get_sentiment)


# Function to label sentiments
def get_label(score):
  if score >= 0.05:
    return "Positive"
  elif score <= -0.05:
    return "Negative"
  else:
    return "Neutral"


df["sentiment"] = df["sentiment_score"].apply(get_label)
print(df)

# Plotting the results
sentiment_counts = (
    df["sentiment"].value_counts()
)
sentiment_counts.plot(kind="bar", color=["green", "red", "gray"])
plt.title("Customer Sentiment Analysis")
plt.xlabel("Sentiment")
plt.ylabel("Count")
plt.show()
df.to_csv('result.csv',index=False)


