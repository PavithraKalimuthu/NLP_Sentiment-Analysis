import streamlit as st
import pandas as pd
from wordcloud import WordCloud
import requests
import re
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
import plotly.express as px
import nltk
nltk.download('stopwords')
nltk.download('wordnet')


# ------------------------- #
# PAGE CONFIG
# ------------------------- #
st.set_page_config(page_title="ChatGPT Review Sentiment Dashboard", layout="wide")
st.title("💬 ChatGPT Review Sentiment Analysis Dashboard")

# ------------------------- #
# HELPER FUNCTIONS
# ------------------------- #
API_TOKEN = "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"
API_URL = "https://router.huggingface.co/hf-inference/models/nlptown/bert-base-multilingual-uncased-sentiment"
HEADERS = {"Authorization": f"Bearer {API_TOKEN}"}

stop_words = set(stopwords.words("english"))
lemmatizer = WordNetLemmatizer()

def clean_text(text):
    text = str(text).lower()
    text = re.sub(r"[^a-z\s]", "", text)
    words = [lemmatizer.lemmatize(w) for w in text.split() if w not in stop_words]
    return " ".join(words)

def query_huggingface(review_text):
    try:
        response = requests.post(API_URL, headers=HEADERS, json={"inputs": review_text})
        response.raise_for_status()
        data = response.json()
        if isinstance(data, list):
            if isinstance(data[0], list):
                label = data[0][0].get("label", "Error")
            else:
                label = data[0].get("label", "Error")
        else:
            label = "Error"
        return label
    except:
        return "Error"

def map_sentiment(label):
    if "1" in label or "2" in label:
        return "Negative"
    elif "3" in label:
        return "Neutral"
    elif "4" in label or "5" in label:
        return "Positive"
    else:
        return "Neutral"

# ------------------------- #
# LOAD DATA
# ------------------------- #
@st.cache_data
def load_data():
    df = pd.read_csv("REVIEWS_WITH_SENTIMENT.csv")
    if "date" in df.columns:
        df["date"] = pd.to_datetime(df["date"], errors="coerce")
    if "review_length" not in df.columns and "cleaned_review" in df.columns:
        df["review_length"] = df["cleaned_review"].astype(str).apply(len)
    df['HF_SENTIMENT_LABEL'] = df['HF_SENTIMENT'].apply(map_sentiment)
    return df

df = load_data()

# ------------------------- #
# INTERACTIVE PREDICTION
# ------------------------- #
st.sidebar.header("💡 Real-Time Sentiment Prediction")
user_input = st.sidebar.text_area("Enter a review to analyze:", "")
if st.sidebar.button("Predict Sentiment"):
    cleaned = clean_text(user_input)
    label = query_huggingface(cleaned)
    sentiment = map_sentiment(label)
    st.sidebar.success(f"Predicted Sentiment: {sentiment}")
    if sentiment == "Positive":
        st.sidebar.markdown("😊 *Positive feedback — users seem satisfied!*")
    elif sentiment == "Neutral":
        st.sidebar.markdown("😐 *Neutral — neither good nor bad experience.*")
    elif sentiment == "Negative":
        st.sidebar.markdown("😞 *Negative feedback — user dissatisfaction detected.*")

# ------------------------- #
# FILTERS
# ------------------------- #
st.sidebar.header("📂 Filter Options")
platforms = st.sidebar.multiselect("Select Platforms", df["platform"].dropna().unique())
locations = st.sidebar.multiselect("Select Locations", df["location"].dropna().unique())

filtered_df = df.copy()
if platforms:
    filtered_df = filtered_df[filtered_df["platform"].isin(platforms)]
if locations:
    filtered_df = filtered_df[filtered_df["location"].isin(locations)]

# ------------------------- #
# VISUALIZATIONS WITH PLOTLY
# ------------------------- #
st.header("1️⃣ Overall Sentiment of User Reviews")
sentiment_counts = filtered_df["HF_SENTIMENT_LABEL"].value_counts().reset_index()
sentiment_counts.columns = ["Sentiment","Count"]
fig1 = px.pie(sentiment_counts, names="Sentiment", values="Count", color="Sentiment",
              color_discrete_map={"Positive":"lightgreen","Neutral":"gold","Negative":"lightcoral"})
st.plotly_chart(fig1, use_container_width=True)

st.header("2️⃣ How does sentiment vary by rating?")
fig2 = px.histogram(filtered_df, x="rating", color="HF_SENTIMENT_LABEL",
                    barmode="group", color_discrete_map={"Positive":"lightgreen","Neutral":"gold","Negative":"lightcoral"})
st.plotly_chart(fig2, use_container_width=True)

st.header("3️⃣ Common Keywords by Sentiment")
col1, col2, col3 = st.columns(3)
for sentiment, col in zip(["Positive","Neutral","Negative"], [col1, col2, col3]):
    text = " ".join(filtered_df[filtered_df["HF_SENTIMENT_LABEL"]==sentiment]["cleaned_review"].astype(str))
    if text.strip():
        wc = WordCloud(width=300, height=200, background_color="white").generate(text)
        col.image(wc.to_array(), caption=f"{sentiment} Reviews", use_container_width=True)  # <-- changed here


st.header("4️⃣ Sentiment Over Time")
if "date" in filtered_df.columns:
    trend = filtered_df.groupby([filtered_df["date"].dt.to_period("M"), "HF_SENTIMENT_LABEL"]).size().unstack(fill_value=0)
    trend.index = trend.index.to_timestamp()
    fig4 = px.line(trend, x=trend.index, y=trend.columns, labels={"value":"Count","date":"Month"})
    st.plotly_chart(fig4, use_container_width=True)

st.header("5️⃣ Verified vs Non-Verified Reviews")
fig5 = px.histogram(filtered_df, x="verified_purchase", color="HF_SENTIMENT_LABEL",
                    barmode="group", color_discrete_map={"Positive":"lightgreen","Neutral":"gold","Negative":"lightcoral"})
st.plotly_chart(fig5, use_container_width=True)

st.header("6️⃣ Review Length vs Sentiment")
fig6 = px.box(filtered_df, x="HF_SENTIMENT_LABEL", y="review_length", color="HF_SENTIMENT_LABEL",
              color_discrete_map={"Positive":"lightgreen","Neutral":"gold","Negative":"lightcoral"})
st.plotly_chart(fig6, use_container_width=True)

st.header("7️⃣ Sentiment by Location (Top 10)")
if "location" in filtered_df.columns:
    loc_sentiment = filtered_df.groupby("location")["HF_SENTIMENT_LABEL"].value_counts(normalize=True).unstack().fillna(0)
    top_locations = loc_sentiment.sum(axis=1).nlargest(10).index
    loc_sentiment_top = loc_sentiment.loc[top_locations].reset_index()
    fig7 = px.bar(loc_sentiment_top, x="location", y=["Positive","Neutral","Negative"], barmode="group")
    st.plotly_chart(fig7, use_container_width=True)

st.header("8️⃣ Sentiment by Platform")
if "platform" in filtered_df.columns:
    platform_sentiment = filtered_df.groupby("platform")["HF_SENTIMENT_LABEL"].value_counts(normalize=True).unstack().fillna(0).reset_index()
    fig8 = px.bar(platform_sentiment, x="platform", y=["Positive","Neutral","Negative"], barmode="group")
    st.plotly_chart(fig8, use_container_width=True)

st.header("9️⃣ Sentiment by ChatGPT Version")
if "version" in filtered_df.columns:
    version_sentiment = filtered_df.groupby("version")["HF_SENTIMENT_LABEL"].value_counts(normalize=True).unstack().fillna(0).reset_index()
    fig9 = px.bar(version_sentiment, x="version", y=["Positive","Neutral","Negative"], barmode="group")
    st.plotly_chart(fig9, use_container_width=True)

st.header("🔟 Negative Feedback Themes")
neg_text = " ".join(filtered_df[filtered_df["HF_SENTIMENT_LABEL"]=="Negative"]["cleaned_review"].astype(str))
if neg_text.strip():
    neg_wc = WordCloud(width=500, height=250, background_color="white").generate(neg_text)
    st.image(neg_wc.to_array(), caption="Most Frequent Terms in Negative Reviews")

st.success("✅ Dashboard Loaded Successfully!")
