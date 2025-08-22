import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.linear_model import PassiveAggressiveClassifier
from sklearn.metrics import accuracy_score, confusion_matrix
import nltk

# Download NLTK stopwords
nltk.download('stopwords')

# Load dataset
df = pd.read_csv('fake_news.csv')

# Inspect the first few rows
print(df.head())

# Separate features (X) and target labels (y)
X = df['text']
y = df['label']

# Split data into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=7)

# Initialize TfidfVectorizer
tfidf = TfidfVectorizer(stop_words='english', max_df=0.7)

# Fit and transform the training data
X_train_tfidf = tfidf.fit_transform(X_train)

# Transform the test data (using the same fit as training data)
X_test_tfidf = tfidf.transform(X_test)

# Initialize the PassiveAggressiveClassifier
pac = PassiveAggressiveClassifier(max_iter=50)

# Train the classifier
pac.fit(X_train_tfidf, y_train)

# Make predictions on the test set
y_pred = pac.predict(X_test_tfidf)

# Calculate accuracy
print(f'Accuracy: {accuracy_score(y_test, y_pred)}')

# Confusion Matrix
print('Confusion Matrix:')
print(confusion_matrix(y_test, y_pred))
