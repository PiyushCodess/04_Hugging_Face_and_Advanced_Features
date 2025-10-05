from transformers import pipeline

sentiment_analyzer = pipeline("sentiment-analysis")

texts = [
    "I love learning AI, it's so exciting!",
    "This project is really frustrating and hard to complete."
]

for t in texts:
    print(f"Text: {t}")
    print("Sentiment:", sentiment_analyzer(t)[0])
