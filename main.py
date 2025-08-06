import streamlit as st
import joblib
import pandas as pd
import re
import string
from sklearn.feature_extraction.text import TfidfVectorizer

def wordopt(t):  
    t = t.lower()  
    t = re.sub('\[.*?\]', '', t)  
    t = re.sub("\\W", " ", t)  
    t = re.sub('https?://\S+|www\.\S+', '', t)  
    t = re.sub('<.*?>+', '', t)  
    t = re.sub('[%s]' % re.escape(string.punctuation), '', t)  
    t = re.sub('\n', '', t)  
    t = re.sub('\w*\d\w*', '', t)      
    return t  

# Load vectorizer and models
vectorization = joblib.load('vectorizer.pkl')
LR = joblib.load('logistic_regression_model.pkl')
RFC = joblib.load('random_forest_model.pkl')

def predict_news(news):
    processed_text = wordopt(news)
    text_vector = vectorization.transform([processed_text])
    pred_LR = LR.predict(text_vector)
    pred_RFC = RFC.predict(text_vector)
    
    if pred_LR or pred_RFC:
        return "Real News"
    else:
        return "Fake News"

# Streamlit UI
st.title("Fake News Detection App")
st.subheader("Enter news text below and check if it's real or fake")

news_text = st.text_area("Enter News Text:")
if st.button("Check News"):
    if news_text.strip():
        result = predict_news(news_text)
        st.write("### Prediction: ", result)
    else:
        st.warning("Please enter some text to analyze.")
