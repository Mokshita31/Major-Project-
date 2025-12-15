import streamlit as st
import pickle 
import re
from nltk.stem.porter import PorterStemmer
from sklearn.feature_extraction.text import CountVectorizer
import pandas as pd 
import numpy as np 
import nltk
nltk.download('stopwords')
from nltk.corpus import stopwords
Reviewdata = pd.read_csv("Restaurant_Reviews.tsv",delimiter = '\t', quoting = 3)
loaded_classifier = None
st.subheader("Restaurant Reviews Analysis")
with open('model.pkl', 'rb') as f:
    loaded_classifier = pickle.load(f)
corpus = []
for i in range(0, 1000):
    review = re.sub('[^a-zA-Z]', ' ' , Reviewdata['Review'][i])
    review = review.lower()
    review = review.split()
    ps = PorterStemmer()
    review = [ps.stem(word) for word in review
          if not word in set(stopwords.words('english'))]
    review = ' '.join(review)
    corpus.append(review)
cv = CountVectorizer(max_features = 1500)
cv.fit_transform(corpus)
def predict_sentiment(sample_review):
    sample_review = re.sub('[^a-zA-Z]', '  ' , sample_review)
    sample_review = sample_review.lower()
    sample_review_words = sample_review.split()
    sample_review = [word for word in sample_review_words if not word in set(stopwords.words('english'))]
    ps = PorterStemmer()
    final_review = [ps.stem(word) for word in sample_review]
    final_review = ' '.join(final_review)
    temp = cv.transform([final_review]).toarray()
    return  loaded_classifier.predict(temp)
user_input = st.text_input("Enter some text:", "")
clicked = st.button("submit")
# Check if the button is clicked
if clicked:
    Output = predict_sentiment(user_input)
    if Output == 0:
        st.text("negative sentiment")
    else:
        st.text("positive sentiment")



    
