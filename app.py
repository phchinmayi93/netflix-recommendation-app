import streamlit as st
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# Load dataset
df = pd.read_csv("netflix_titles.csv")

# Fill missing values
df['director'] = df['director'].fillna("Unknown")
df['country'] = df['country'].fillna("Unknown")
df['cast'] = df['cast'].fillna("Unknown")

# Combine features
df['content'] = df['listed_in'] + " " + df['description']

# TF-IDF
tfidf = TfidfVectorizer(stop_words='english')
tfidf_matrix = tfidf.fit_transform(df['content'])

# Cosine similarity
cosine_sim = cosine_similarity(tfidf_matrix, tfidf_matrix)

# Recommendation function
def recommend(title):
    index = df[df['title'] == title].index[0]
    scores = list(enumerate(cosine_sim[index]))
    scores = sorted(scores, key=lambda x: x[1], reverse=True)
    top_movies = scores[1:6]
    return [df.iloc[i[0]]['title'] for i in top_movies]

# UI
st.title("🎬 Netflix Recommendation System")

movie = st.selectbox("Select a Movie", df['title'])

if st.button("Recommend"):
    results = recommend(movie)
    st.write("### Recommended Movies:")
    for r in results:
        st.write(r)