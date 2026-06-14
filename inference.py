import joblib

model = joblib.load("models/lr_model.pkl")
vectorizer = joblib.load("models/vectorizer.pkl")

review = input("Enter a review: ")

review_vector = vectorizer.transform([review])

prediction = model.predict(review_vector)

if prediction[0] == 1:
    print("Positive Review 😊")
else:
    print("Negative Review 😞")