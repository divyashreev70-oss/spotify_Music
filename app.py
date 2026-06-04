import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go

# ==========================================================
# PAGE CONFIG
# ==========================================================

st.set_page_config(
    page_title="Spotify Popularity Analytics",
    page_icon="🎵",
    layout="wide"
)

# ==========================================================
# CUSTOM CSS
# ==========================================================

st.markdown("""
<style>

.main {
    background-color: #0E1117;
}

.metric-card {
    background-color: #1E293B;
    padding: 20px;
    border-radius: 15px;
}

h1,h2,h3 {
    color:white;
}

</style>
""", unsafe_allow_html=True)

# ==========================================================
# LOAD DATA
# ==========================================================

@st.cache_data
def load_data():
    return pd.read_csv("data/high_popularity_spotify_data.csv")

df = load_data()

# ==========================================================
# SIDEBAR
# ==========================================================

st.sidebar.title("🎧 Spotify Analytics")

genre = st.sidebar.multiselect(
    "Genre",
    options=sorted(df["playlist_genre"].unique()),
    default=sorted(df["playlist_genre"].unique())
)

artist_search = st.sidebar.text_input("Artist Name")

popularity_range = st.sidebar.slider(
    "Popularity",
    int(df.track_popularity.min()),
    int(df.track_popularity.max()),
    (
        int(df.track_popularity.min()),
        int(df.track_popularity.max())
    )
)

# ==========================================================
# FILTER DATA
# ==========================================================

filtered = df[
    (df["playlist_genre"].isin(genre)) &
    (df["track_popularity"].between(
        popularity_range[0],
        popularity_range[1]
    ))
]

if artist_search:
    filtered = filtered[
        filtered["track_artist"]
        .str.contains(artist_search, case=False, na=False)
    ]

# ==========================================================
# HEADER
# ==========================================================

st.title("🎵 Spotify Popularity Analytics Dashboard")

st.markdown("""
Comprehensive analysis of highly popular Spotify tracks,
artists, genres and audio features.
""")

# ==========================================================
# KPI SECTION
# ==========================================================

col1,col2,col3,col4 = st.columns(4)

with col1:
    st.metric(
        "Tracks",
        f"{len(filtered):,}"
    )

with col2:
    st.metric(
        "Artists",
        filtered["track_artist"].nunique()
    )

with col3:
    st.metric(
        "Genres",
        filtered["playlist_genre"].nunique()
    )

with col4:
    st.metric(
        "Avg Popularity",
        round(filtered["track_popularity"].mean(),2)
    )

# ==========================================================
# POPULARITY DISTRIBUTION
# ==========================================================

st.subheader("📈 Popularity Distribution")

fig = px.histogram(
    filtered,
    x="track_popularity",
    nbins=25,
    title="Track Popularity Distribution"
)

st.plotly_chart(fig, use_container_width=True)

# ==========================================================
# GENRE ANALYSIS
# ==========================================================

st.subheader("🎼 Genre Analysis")

genre_stats = (
    filtered
    .groupby("playlist_genre")
    .agg({
        "track_popularity":"mean"
    })
    .reset_index()
)

fig = px.bar(
    genre_stats,
    x="playlist_genre",
    y="track_popularity",
    title="Average Popularity by Genre"
)

st.plotly_chart(fig, use_container_width=True)

# ==========================================================
# TOP ARTISTS
# ==========================================================

st.subheader("⭐ Top Artists")

artist_stats = (
    filtered.groupby("track_artist")
    .agg({
        "track_popularity":"mean"
    })
    .reset_index()
    .sort_values(
        "track_popularity",
        ascending=False
    )
    .head(20)
)

fig = px.bar(
    artist_stats,
    x="track_artist",
    y="track_popularity",
    title="Top 20 Artists"
)

st.plotly_chart(fig, use_container_width=True)

# ==========================================================
# TOP TRACKS
# ==========================================================

st.subheader("🔥 Top Songs")

top_tracks = (
    filtered[
        [
            "track_name",
            "track_artist",
            "track_popularity",
            "playlist_genre"
        ]
    ]
    .sort_values(
        "track_popularity",
        ascending=False
    )
    .head(25)
)

st.dataframe(
    top_tracks,
    use_container_width=True
)

# ==========================================================
# AUDIO FEATURES
# ==========================================================

st.subheader("🎚 Audio Feature Analysis")

audio_features = [
    'danceability',
    'energy',
    'valence',
    'tempo',
    'speechiness',
    'acousticness',
    'instrumentalness',
    'liveness',
    'loudness'
]

feature = st.selectbox(
    "Select Feature",
    audio_features
)

fig = px.box(
    filtered,
    x="playlist_genre",
    y=feature,
    title=f"{feature} by Genre"
)

st.plotly_chart(fig, use_container_width=True)

# ==========================================================
# CORRELATION HEATMAP
# ==========================================================

st.subheader("📊 Correlation Heatmap")

corr_cols = [
    'danceability',
    'energy',
    'valence',
    'tempo',
    'speechiness',
    'acousticness',
    'instrumentalness',
    'liveness',
    'loudness',
    'track_popularity'
]

corr = filtered[corr_cols].corr()

fig = px.imshow(
    corr,
    text_auto=True,
    aspect="auto",
    title="Feature Correlation Matrix"
)

st.plotly_chart(fig, use_container_width=True)

# ==========================================================
# POPULARITY VS FEATURES
# ==========================================================

st.subheader("🔍 Popularity Driver Analysis")

feature_x = st.selectbox(
    "Feature for Analysis",
    audio_features,
    key="feature_analysis"
)

fig = px.scatter(
    filtered,
    x=feature_x,
    y="track_popularity",
    color="playlist_genre",
    hover_data=["track_name","track_artist"],
    title=f"{feature_x} vs Popularity"
)

st.plotly_chart(fig, use_container_width=True)

# ==========================================================
# INSIGHTS SECTION
# ==========================================================

st.subheader("💡 AI Style Insights")

avg_pop = filtered["track_popularity"].mean()

best_genre = (
    filtered.groupby("playlist_genre")
    ["track_popularity"]
    .mean()
    .idxmax()
)

best_artist = (
    filtered.groupby("track_artist")
    ["track_popularity"]
    .mean()
    .idxmax()
)

st.info(f"""
### Key Insights

• Average Track Popularity: **{avg_pop:.2f}**

• Highest Performing Genre:
**{best_genre}**

• Highest Performing Artist:
**{best_artist}**

• Correlation heatmap identifies audio features
most associated with popularity.

• Explore scatter plots to understand
feature-driven success patterns.
""")

# ==========================================================
# DOWNLOAD DATA
# ==========================================================

st.subheader("⬇ Download Filtered Dataset")

csv = filtered.to_csv(index=False)

st.download_button(
    label="Download CSV",
    data=csv,
    file_name="spotify_filtered.csv",
    mime="text/csv"
)

# ==========================================================
# RAW DATA
# ==========================================================

with st.expander("View Dataset"):
    st.dataframe(
        filtered,
        use_container_width=True
    )
