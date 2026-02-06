import streamlit as st
import pickle
import pandas as pd

# Load model
with open("movie_model.pkl", "rb") as f:
    moviemat = pickle.load(f)

with open("ratings.pkl", "rb") as f:
    ratings = pickle.load(f)

# Recommendation function
def recommend(movie_name, min_ratings=100):
    if movie_name not in moviemat.columns:
        return []

    movie_ratings = moviemat[movie_name]
    similarities = moviemat.corrwith(movie_ratings)

    corr_df = pd.DataFrame(similarities, columns=["Correlation"])
    corr_df.dropna(inplace=True)

    corr_df = corr_df.join(ratings["num of ratings"])

    corr_df = corr_df[corr_df["num of ratings"] > min_ratings]

    recommendations = corr_df.sort_values("Correlation", ascending=False).head(10)
    return recommendations.index.tolist()[1:]

# UI
st.set_page_config(page_title="Movie Recommender", layout="centered")

st.title("🎬 Movie Recommendation System")
st.write("Select a movie and get similar recommendations")

movie = st.selectbox("Choose a movie", sorted(moviemat.columns))

if st.button("Recommend 🎥"):
    results = recommend(movie)

    if results:
        st.subheader("Recommended Movies:")
        for m in results:
            st.write("👉", m)
    else:
        st.warning("Not enough data to recommend.")
