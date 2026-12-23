
import joblib

# Load the trained model
model = joblib.load("sentiment_model.pkl")

print("IMDB Sentiment Analysis")
print("----------------------")

while True:
    # Get a review from the user
    review = input("\nEnter an English movie review (or type 'exit'): ")

    if review.lower() == "exit":
        print("Program terminated.")
        break

    # Predict the sentiment
    prediction = model.predict([review])[0]

    # Calculate prediction probabilities
    probabilities = model.predict_proba([review])[0]

    # Get class labels
    classes = model.classes_

    # Display the result
    print("\nPredicted Sentiment:", prediction.upper())

    for label, probability in zip(classes, probabilities):
        print(f"{label.capitalize()} Probability: {probability * 100:.2f}%")
