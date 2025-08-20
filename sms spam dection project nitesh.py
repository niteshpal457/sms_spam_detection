import numpy as np
import pandas as pd
import nltk
import os
import string
import pprint
from collections import Counter
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

print("Current working directory:", os.getcwd())

# Load dataset
df_sms = pd.read_csv('spam.csv', encoding='latin-1')

# Drop columns if they exist
cols_to_drop = ["Unnamed: 2", "Unnamed: 3", "Unnamed: 4"]
df_sms = df_sms.drop(columns=[c for c in cols_to_drop if c in df_sms.columns])

# Rename columns
df_sms = df_sms.rename(columns={"v1": "label", "v2": "sms"})

print(df_sms.head())
print(f"Dataset size: {len(df_sms)} rows")
print(df_sms.label.value_counts())
print(df_sms.describe())

# Add message length column
df_sms['length'] = df_sms['sms'].apply(len)
print(df_sms.head())

# Plot histogram of lengths
df_sms['length'].plot(bins=50, kind='hist')
plt.show()

df_sms.hist(column='length', by='label', bins=50, figsize=(10, 4))
plt.show()

# Encode labels: ham=0, spam=1
df_sms['label'] = df_sms['label'].map({'ham': 0, 'spam': 1})

print(df_sms.shape)
print(df_sms.head())

# Example text preprocessing
documents = [
    'Hello, how are you!',
    'Win money, win from home.',
    'Call me now.',
    'Hello, Call hello you tomorrow?'
]

# Lowercase
lower_case_documents = [d.lower() for d in documents]
print(lower_case_documents)

# Remove punctuation
sans_punctuation_documents = [
    d.translate(str.maketrans("", "", string.punctuation))
    for d in lower_case_documents
]
print("PRINT FOR I WALA SENTENCE", sans_punctuation_documents)

# Tokenize
preprocessed_documents = [[w for w in d.split()] for d in sans_punctuation_documents]
print(preprocessed_documents)

# Frequency list
frequency_list = [Counter(d) for d in preprocessed_documents]
pprint.pprint(frequency_list)

# Vectorize example docs
count_vector = CountVectorizer()
count_vector.fit(documents)
print(count_vector.get_feature_names_out())

doc_array = count_vector.transform(documents).toarray()
print(doc_array)

frequency_matrix = pd.DataFrame(doc_array, columns=count_vector.get_feature_names_out())
print(frequency_matrix)

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    df_sms['sms'], df_sms['label'], test_size=0.20, random_state=1
)

# Ensure y_train and y_test are NumPy arrays (not tuples)
y_train = np.array(y_train, dtype=int)
y_test = np.array(y_test, dtype=int)

# Vectorize training & test data
count_vector = CountVectorizer()
training_data = count_vector.fit_transform(X_train)
testing_data = count_vector.transform(X_test)

# Train Naive Bayes model
naive_bayes = MultinomialNB()
naive_bayes.fit(training_data, y_train)

# Predictions
predictions = naive_bayes.predict(testing_data)

# Evaluation
print('Accuracy score: {}'.format(accuracy_score(y_test, predictions)))
print('Precision score: {}'.format(precision_score(y_test, predictions)))
print('Recall score: {}'.format(recall_score(y_test, predictions)))
print('F1 score: {}'.format(f1_score(y_test, predictions)))
