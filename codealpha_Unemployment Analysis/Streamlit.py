import streamlit as st
import pandas as pd
import plotly.express as px

st.title("Unemployment Analysis Dashboard")

df = pd.read_csv("Cleaned_Data.csv")

st.subheader("Dataset")
st.dataframe(df.head())

st.subheader("Unemployment by State")

fig = px.bar(
    df,
    x="Region",
    y=" Estimated Unemployment Rate (%)"
)

st.plotly_chart(fig)

st.subheader("Distribution")

fig2 = px.histogram(
    df,
    x=" Estimated Unemployment Rate (%)"
)

st.plotly_chart(fig2)

st.subheader("Correlation")

st.write(
    df.select_dtypes(include='number').corr()
)