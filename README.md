## Model Comparison

Two sentiment classification approaches were evaluated:

### 1. TF-IDF + Logistic Regression
- Test Accuracy: 89.27%
- Fast training time
- Low computational requirements

### 2. LSTM
- Test Accuracy: 85.15%
- Captures word sequence information
- Higher computational cost

### Conclusion

Although LSTM is a deep learning approach capable of learning contextual relationships, it showed signs of overfitting on this dataset. TF-IDF with Logistic Regression achieved better test accuracy and required significantly fewer resources. Therefore, Logistic Regression was selected as the final model.