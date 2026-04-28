import os
import joblib

from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.metrics import classification_report
from sklearn.metrics import confusion_matrix

from preprocess import preprocess_data
from config import (
DATA_PATH,
TEST_SIZE,
RANDOM_STATE,
MAX_FEATURES,
MODEL_PATH
)


os.makedirs('../models',exist_ok=True)

print('Loading data...')

X,y=preprocess_data(r'C:\Users\shiva\OneDrive\Desktop\resume-role-classifier\data\resume_dataset.csv')


X_train,X_test,y_train,y_test=train_test_split(
X,
y,
test_size=TEST_SIZE,
random_state=RANDOM_STATE
)


model=Pipeline([
(
'vectorizer',
TfidfVectorizer(
max_features=MAX_FEATURES,
ngram_range=(1,2)
)
),
(
'classifier',
LogisticRegression(
max_iter=3000
)
)
])


print('Training model...')

model.fit(
X_train,
y_train
)


predictions=model.predict(X_test)
predictions=model.predict(X_test)


print('\nAccuracy:')
print(
accuracy_score(
y_test,predictions)
)

print('\nClassification Report:\n')
print(
classification_report(
y_test,predictions)
)

print('\nConfusion Matrix:\n')
print(
confusion_matrix(
y_test,predictions)
)


joblib.dump(
model,
MODEL_PATH
)

print('\nModel saved successfully.')