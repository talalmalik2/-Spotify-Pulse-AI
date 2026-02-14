import pandas as pd
import streamlit as st
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.preprocessing import MinMaxScaler

st.set_page_config(page_title="Pulse AI Pro", page_icon="🎧")

# 1. LOAD DATA (Cached for Speed)
@st.cache_data
def load_data():
    # Load the CSV you downloaded from Kaggle
    df = pd.read_csv("dataset.csv") 
    # Remove duplicates and keep only relevant columns to save memory
    df = df.drop_duplicates(subset=['track_name', 'artists'])
    return df

df = load_data()

# 2. PRE-PROCESS (The CS50AI Logic)
features = ['danceability', 'energy', 'loudness', 'speechiness', 'acousticness', 'instrumentalness', 'liveness', 'valence', 'tempo']
scaler = MinMaxScaler()
df_scaled = scaler.fit_transform(df[features])

# 3. UI HEADER
st.title("🎧 Pulse AI: Pro Discovery")
st.write(f"Analyzing {len(df)} tracks to find your perfect match.")

# 4. SEARCH BOX
search_query = st.text_input("Search for a song or artist:", "Blinding Lights")
matches = df[df['track_name'].str.contains(search_query, case=False, na=False)]

if not matches.empty:
    selected_song = st.selectbox("Select the exact song:", matches['track_name'] + " by " + matches['artists'])
    
    if st.button("Generate Recommendations"):
        # Get index of selected song
        # (We split the selection string to get the name and artist back)
        s_name = selected_song.split(" by ")[0]
        idx = df[df['track_name'] == s_name].index[0]
        
        # Calculate Similarity for just this song vs all others
        # We do this on-the-fly to save memory
        current_song_vector = df_scaled[idx].reshape(1, -1)
        similarity = cosine_similarity(current_song_vector, df_scaled)
        
        # Get Top 5 matches
        sim_scores = list(enumerate(similarity[0]))
        sim_scores = sorted(sim_scores, key=lambda x: x[1], reverse=True)[1:6]
        
        st.subheader("🚀 Pulse AI Recommendations:")
        for i, score in sim_scores:
            col1, col2 = st.columns([3, 1])
            with col1:
                st.write(f"**{df.iloc[i]['track_name']}**")
                st.caption(f"Artist: {df.iloc[i]['artists']} | Genre: {df.iloc[i]['track_genre']}")
            with col2:
                st.write(f"{score:.1%} Match")
else:
    st.warning("No matches found. Try typing another song name.")