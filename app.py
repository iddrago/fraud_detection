import streamlit as st
import numpy as np 
import pandas as pd
import pickle

st.set_page_config(
    page_title="Credit Card Fraud Detector",
    page_icon="💳",
    layout="wide"
)
st.markdown(
    """
    <style>

    .stApp {
        background: linear-gradient(
            135deg,
            #0f172a,
            #111827,
            #1e293b
        );
        color: white;
    }

    h1, h2, h3 {
        color: white;
        font-family: 'Segoe UI', sans-serif;
    }

    .stButton > button {
        width: 100%;
        border-radius: 12px;
        height: 3em;
        background-color: #2563eb;
        color: white;
        font-size: 16px;
        font-weight: bold;
        border: none;
        transition: 0.3s;
    }

    .stButton > button:hover {
        background-color: #1d4ed8;
        transform: scale(1.02);
    }

    .stSlider {
        padding-top: 20px;
        padding-bottom: 20px;
    }

    div[data-testid="stMetric"] {
        background-color: rgba(255,255,255,0.08);
        padding: 15px;
        border-radius: 15px;
    }

    div.stDataFrame {
        background-color: rgba(255,255,255,0.05);
        border-radius: 10px;
        padding: 10px;
    }

    .css-1d391kg {
        background-color: #111827;
    }

    section[data-testid="stSidebar"] {
        background-color: #0f172a;
    }

    </style>
    """,
    unsafe_allow_html=True
)
model = pickle.load(
    open("fraud_model.pkl","rb")
)
st.title("Credit Card Fraud Detection 💳")

st.markdown(
    """
    Detect potentially fraudulent transactions using a 
    trained XGBoost machine learning model
"""
)

st.header("Sample Transaction Testing")

threshold = st.slider(
    "Fraud Detection Threshold",
    0.1,
    0.9,
    0.5
)
legit_sample = pd.read_csv("legit_sample.csv")
fraud_sample = pd.read_csv("fraud_sample.csv")
borderline_sample = pd.read_csv("borderline_sample.csv")
if st.button("Test Legitimate Transaction"):
    input_data = legit_sample

    probability = model.predict_proba(input_data)[:,1]

    prediction = (
        probability >= threshold
    ).astype(int)

    st.metric(
        "Fraud Probability",
        f"{probability[0]*100:.2f}%"
    )

    if prediction[0] ==1:
        st.error("Fraud Detected")
    else:
        st.success("Legitimate Transaction")

if st.button("Test Fraudulent Transaction"):
    input_data = fraud_sample

    probability = model.predict_proba(input_data)[:,1]

    prediction = (
        probability >= threshold
    ).astype(int)

    st.metric(
        "Fraud Probability",
        f"{probability[0]*100:.2f}%"
    )

    if prediction[0] ==1:
        st.error("Fraud Detected")
    else:
        st.success("Legitimate Transaction")   

if st.button("Test Borderline Transaction"):

    input_data = borderline_sample

    probability = model.predict_proba(
        input_data
    )[:,1]

    prediction = (
        probability >= threshold
    ).astype(int)

    st.metric(
        "Fraud Probability",
        f"{probability[0]*100:.2f}%"
    )

    if prediction[0] == 1:
        st.error("Fraud Detected")

    else:
        st.success("Legitimate Transaction")



st.header("Bulk Fraud Detection")

uploaded_file = st.file_uploader(
    "Upload CSV file",
    type=['csv']

)

if uploaded_file is not None:
    df = pd.read_csv(uploaded_file)

    st.subheader("Uploaded Transactions")

    st.dataframe(df.head())
    probabilities = model.predict_proba(df)[:,1]

    predictions = (probabilities >= threshold).astype(int)

    df['Fraud Probability'] = probabilities
    df['Prediction'] = predictions

    st.subheader("Prediction Results")
    st.dataframe(df.head())
    fraud_df = df[df['Prediction']==1]
    st.subheader("Flagged Fraud Transactions")
    st.dataframe(fraud_df)