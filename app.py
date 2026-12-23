
from flask import Flask, render_template, request
import joblib

# Initialize the Flask application
app = Flask(__name__)

# Load the trained sentiment analysis model
model = joblib.load("sentiment_model.pkl")


# Define the home page
@app.route("/", methods=["GET", "POST"])
def home():
    prediction = None
    review = ""
    positive_probability = None
    negative_probability = None

    if request.method == "POST":
        # Get the review submitted by the user
        review = request.form.get("review", "").strip()

        if review:
            # Predict the sentiment
            prediction = model.predict([review])[0]

            # Calculate prediction probabilities
            probabilities = model.predict_proba([review])[0]
            classes = model.classes_

            # Store probabilities for display
            for label, probability in zip(classes, probabilities):
                if label == "positive":
                    positive_probability = round(probability * 100, 2)
                elif label == "negative":
                    negative_probability = round(probability * 100, 2)

    return render_template(
        "index.html",
        prediction=prediction,
        review=review,
        positive_probability=positive_probability,
        negative_probability=negative_probability
    )


# Run the Flask application
if __name__ == "__main__":
    app.run(debug=True)
