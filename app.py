
import streamlit as st
import pandas as pd
import joblib
import plotly.express as px

from preprocess import clean_text

# Page configuration
st.set_page_config(
    page_title="Customer Sentiment Analysis",
    page_icon="📊",
    layout="wide"
)

# Load trained model
@st.cache_resource
def load_model():
    return joblib.load("models/sentiment_model.pkl")

try:
    model = load_model()
except FileNotFoundError:
    st.error("Model not found. Run train_model.py first.")
    st.stop()

# Title
st.title("📊 Customer Sentiment Analysis")
st.write(
    "Analyze customer reviews using Natural Language Processing "
    "and Machine Learning."
)

# Sidebar
st.sidebar.title("Navigation")

page = st.sidebar.radio(
    "Choose an option",
    ["Dashboard", "Analyze Review", "Upload Dataset"]
)

# Predict sentiment
def predict_sentiment(reviews):
    cleaned_reviews = [clean_text(review) for review in reviews]
    return model.predict(cleaned_reviews)

# Analyze individual review
if page == "Analyze Review":

    st.header("Analyze Individual Customer Review")

    review = st.text_area(
        "Enter customer review",
        placeholder="Example: The product quality is excellent!"
    )

    if st.button("Analyze Sentiment"):
        if review.strip():

            prediction = predict_sentiment([review])[0]

            st.subheader("Prediction Result")

            if prediction == "Positive":
                st.success("😊 Positive Sentiment")

            elif prediction == "Negative":
                st.error("😞 Negative Sentiment")

            else:
                st.info("😐 Neutral Sentiment")

            st.write("Predicted Sentiment:", prediction)

        else:
            st.warning("Please enter a customer review.")

# Upload customer reviews
elif page == "Upload Dataset":

    st.header("Upload Customer Reviews")

    uploaded_file = st.file_uploader(
        "Upload CSV file",
        type=["csv"]
    )

    if uploaded_file is not None:

        try:
            data = pd.read_csv(uploaded_file)

            if "review" not in data.columns:
                st.error("CSV must contain a 'review' column.")

            else:
                data = data.dropna(subset=["review"]).copy()
                data["review"] = data["review"].astype(str)

                if data.empty:
                    st.warning("No valid reviews found.")
                    st.stop()

                st.subheader("Uploaded Dataset")
                st.dataframe(data.head(10), use_container_width=True)

                if st.button("Predict All Sentiments"):

                    data["sentiment"] = predict_sentiment(
                        data["review"].tolist()
                    )

                    st.session_state["results"] = data

                    st.success("Sentiment analysis completed!")

        except Exception as e:
            st.error(f"Unable to process CSV: {e}")

    # Display predictions
    if "results" in st.session_state:

        results = st.session_state["results"]

        st.subheader("Prediction Results")
        st.dataframe(results, use_container_width=True)

        csv_data = results.to_csv(index=False).encode("utf-8")

        st.download_button(
            label="Download Results for Power BI",
            data=csv_data,
            file_name="customer_sentiment_results.csv",
            mime="text/csv"
        )

# Dashboard
elif page == "Dashboard":

    st.header("Customer Sentiment Dashboard")

    if "results" not in st.session_state:

        st.info(
            "Upload a customer reviews CSV and predict sentiments "
            "to view the dashboard."
        )

    else:

        results = st.session_state["results"]

        total_reviews = len(results)
        counts = results["sentiment"].value_counts()

        positive = counts.get("Positive", 0)
        negative = counts.get("Negative", 0)
        neutral = counts.get("Neutral", 0)

        # KPI metrics
        col1, col2, col3, col4 = st.columns(4)

        col1.metric("Total Reviews", total_reviews)
        col2.metric("Positive Reviews", positive)
        col3.metric("Negative Reviews", negative)
        col4.metric("Neutral Reviews", neutral)

        # Sentiment distribution
        st.subheader("Sentiment Distribution")

        sentiment_df = pd.DataFrame({
            "Sentiment": ["Positive", "Negative", "Neutral"],
            "Count": [positive, negative, neutral]
        })

        fig = px.pie(
            sentiment_df,
            names="Sentiment",
            values="Count",
            hole=0.4,
            title="Customer Sentiment Distribution"
        )

        st.plotly_chart(fig, use_container_width=True)

        # Bar chart
        st.subheader("Sentiment Comparison")

        bar_fig = px.bar(
            sentiment_df,
            x="Sentiment",
            y="Count",
            color="Sentiment",
            text="Count",
            title="Number of Reviews by Sentiment"
        )

        st.plotly_chart(bar_fig, use_container_width=True)

        # Review table
        st.subheader("Customer Review Details")

        selected_sentiment = st.selectbox(
            "Filter by sentiment",
            ["All", "Positive", "Negative", "Neutral"]
        )

        if selected_sentiment != "All":
            filtered_data = results[
                results["sentiment"] == selected_sentiment
            ]
        else:
            filtered_data = results

        st.dataframe(filtered_data, use_container_width=True)

        csv_data = results.to_csv(index=False).encode("utf-8")

        st.download_button(
            "Export Dashboard Data for Power BI",
            data=csv_data,
            file_name="customer_sentiment_results.csv",
            mime="text/csv"
        )