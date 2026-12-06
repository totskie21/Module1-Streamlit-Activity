
# Import packages
import streamlit as st
import pandas as pd
import os
import plotly.express as px
from google import genai
from google.genai import types
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

# Initialize Gemini client
api_key = os.getenv("GEMINI_API_KEY")

if not api_key:
    st.error("Gemini API key not found. Please check your .env file.")
    st.stop()

client = genai.Client(api_key=api_key)

# Helper function to get dataset path
def get_dataset_path():
    current_dir = os.path.dirname(os.path.abspath(__file__))
    csv_path = os.path.join(
        current_dir, "..", "..", "..", "data", "customer_reviews.csv"
    )
    return csv_path


# Function to get sentiment using Gemini
@st.cache_data
def get_sentiment(text):

    if not text or pd.isna(text):
        return "Neutral"

    try:
        response = client.models.generate_content(
            model="gemini-3.5-flash-lite",
            contents=f"Classify the sentiment of this customer review:\n\n{text}",
            config=types.GenerateContentConfig(
                system_instruction=(
                    "You are a sentiment analysis classifier. "
                    "Classify the customer review into exactly one "
                    "of these categories: Positive, Negative, or Neutral. "
                    "Return only the category name."
                ),
                temperature=0,
                max_output_tokens=10
            )
        )

        sentiment = response.text.strip().capitalize()

        if sentiment in ["Positive", "Negative", "Neutral"]:
            return sentiment

        return "Neutral"

    except Exception as e:
        st.error(f"Gemini API error: {e}")
        return "Neutral"


# Streamlit Dashboard
st.title("🔍 GenAI Sentiment Analysis Dashboard")
st.write("This is your Gemini-powered data processing app.")

# Layout two buttons side by side
col1, col2 = st.columns(2)

with col1:
    if st.button("📥 Load Dataset"):
        try:
            csv_path = get_dataset_path()
            df = pd.read_csv(csv_path)

            st.session_state["df"] = df.head(10).copy()

            st.success("Dataset loaded successfully!")

        except FileNotFoundError:
            st.error("Dataset not found. Please check the file path.")

        except Exception as e:
            st.error(f"Error loading dataset: {e}")


with col2:
    if st.button("🔍 Analyze Sentiment"):

        if "df" in st.session_state:

            try:
                with st.spinner("Analyzing sentiment using Gemini..."):

                    st.session_state["df"].loc[:, "Sentiment"] = (
                        st.session_state["df"]["SUMMARY"]
                        .apply(get_sentiment)
                    )

                st.success("Sentiment analysis completed!")

            except Exception as e:
                st.error(f"Something went wrong: {e}")

        else:
            st.warning("Please ingest the dataset first.")


# Display dataset if it exists
if "df" in st.session_state:

    # Product filter dropdown
    st.subheader("🔍 Filter by Product")

    product = st.selectbox(
        "Choose a product",
        ["All Products"] +
        list(st.session_state["df"]["PRODUCT"].dropna().unique())
    )

    st.subheader(f"📁 Reviews for {product}")

    if product != "All Products":
        filtered_df = st.session_state["df"][
            st.session_state["df"]["PRODUCT"] == product
        ]
    else:
        filtered_df = st.session_state["df"]

    st.dataframe(filtered_df, use_container_width=True)

    # Visualization if sentiment analysis has been performed
    if "Sentiment" in st.session_state["df"].columns:

        st.subheader(f"📊 Sentiment Breakdown for {product}")

        # Get sentiment distribution
        sentiment_counts = (
            filtered_df["Sentiment"]
            .value_counts()
            .reindex(["Negative", "Neutral", "Positive"], fill_value=0)
            .reset_index()
        )

        sentiment_counts.columns = ["Sentiment", "Count"]

        # Define sentiment colors
        sentiment_colors = {
            "Negative": "red",
            "Neutral": "lightgray",
            "Positive": "green"
        }

        # Create Plotly bar chart
        fig = px.bar(
            sentiment_counts,
            x="Sentiment",
            y="Count",
            title=f"Distribution of Sentiment Classifications - {product}",
            labels={
                "Sentiment": "Sentiment Category",
                "Count": "Number of Reviews"
            },
            color="Sentiment",
            color_discrete_map=sentiment_colors,
            category_orders={
                "Sentiment": ["Negative", "Neutral", "Positive"]
            }
        )

        fig.update_layout(
            xaxis_title="Sentiment Category",
            yaxis_title="Number of Reviews",
            showlegend=False
        )

        st.plotly_chart(fig, use_container_width=True)
