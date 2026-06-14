import pandas as pd
import re
import joblib
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.metrics import confusion_matrix

from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Embedding, LSTM, Dense

# =====================================
# Load Dataset
# =====================================

df = pd.read_csv("data/IMDB Dataset.csv")

# =====================================
# Clean Text
# =====================================

def clean_text(text):
    text = text.lower()
    text = re.sub(r"<.*?>", "", text)
    text = re.sub(r"[^a-zA-Z ]", "", text)
    return text

df["review"] = df["review"].apply(clean_text)

# =====================================
# Convert Labels
# =====================================

df["sentiment"] = df["sentiment"].map({
    "positive": 1,
    "negative": 0
})

# =====================================
# Train-Test Split
# =====================================

X_train, X_test, y_train, y_test = train_test_split(
    df["review"],
    df["sentiment"],
    test_size=0.2,
    random_state=42
)

# =====================================
# Tokenization
# =====================================

tokenizer = Tokenizer(num_words=10000)

tokenizer.fit_on_texts(X_train)

X_train_seq = tokenizer.texts_to_sequences(X_train)
X_test_seq = tokenizer.texts_to_sequences(X_test)

# =====================================
# Padding
# =====================================

X_train_pad = pad_sequences(X_train_seq, maxlen=200)
X_test_pad = pad_sequences(X_test_seq, maxlen=200)

print("Training Shape:", X_train_pad.shape)
print("Testing Shape:", X_test_pad.shape)

# =====================================
# Build LSTM Model
# =====================================

model = Sequential([
    Embedding(
        input_dim=10000,
        output_dim=128
    ),
    LSTM(64),
    Dense(1, activation="sigmoid")
])

model.compile(
    optimizer="adam",
    loss="binary_crossentropy",
    metrics=["accuracy"]
)

# =====================================
# Train Model
# =====================================

history = model.fit(
    X_train_pad,
    y_train,
    validation_split=0.2,
    epochs=5,
    batch_size=64
)

# =====================================
# Evaluate Model
# =====================================

loss, accuracy = model.evaluate(
    X_test_pad,
    y_test,
    verbose=1
)

print(f"\nTest Accuracy: {accuracy*100:.2f}%")

# =====================================
# Accuracy Plot
# =====================================

plt.figure(figsize=(8, 5))
plt.plot(history.history["accuracy"])
plt.plot(history.history["val_accuracy"])
plt.title("LSTM Accuracy")
plt.xlabel("Epoch")
plt.ylabel("Accuracy")
plt.legend(["Train", "Validation"])

plt.savefig("outputs/plots/lstm_accuracy.png")
plt.close()

# =====================================
# Loss Plot
# =====================================

plt.figure(figsize=(8, 5))
plt.plot(history.history["loss"])
plt.plot(history.history["val_loss"])
plt.title("LSTM Loss")
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.legend(["Train", "Validation"])

plt.savefig("outputs/plots/lstm_loss.png")
plt.close()

# =====================================
# Confusion Matrix
# =====================================

y_pred = model.predict(X_test_pad)

y_pred = (y_pred > 0.5).astype(int)

cm = confusion_matrix(y_test, y_pred)

plt.figure(figsize=(6, 4))
sns.heatmap(
    cm,
    annot=True,
    fmt="d"
)

plt.title("LSTM Confusion Matrix")
plt.xlabel("Predicted")
plt.ylabel("Actual")

plt.savefig("outputs/plots/lstm_confusion_matrix.png")
plt.close()

# =====================================
# Save Model & Tokenizer
# =====================================

model.save("models/lstm_model.keras")

joblib.dump(
    tokenizer,
    "models/tokenizer.pkl"
)

print("\nLSTM Model Saved Successfully!")
print("Tokenizer Saved Successfully!")
print("Confusion Matrix Saved!")
print("Accuracy Plot Saved!")
print("Loss Plot Saved!")