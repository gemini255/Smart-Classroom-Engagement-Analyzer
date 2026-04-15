import streamlit as st
import pandas as pd

st.set_page_config(page_title="Smart Classroom Dashboard", layout="wide")

st.title("📊 Smart Classroom Engagement Dashboard")

# Column names
cols = ["time", "total", "engaged", "not_engaged", "engagement_percent"]

# Load CSV
df = pd.read_csv("outputs/engagement_log.csv", names=cols)

# Show latest metrics
latest = df.iloc[-1]

c1, c2, c3, c4 = st.columns(4)

c1.metric("Total Students", int(latest["total"]))
c2.metric("Engaged", int(latest["engaged"]))
c3.metric("Not Engaged", int(latest["not_engaged"]))
c4.metric("Engagement %", f'{int(latest["engagement_percent"])}%')

st.subheader("📈 Engagement Trend")
st.line_chart(df["engagement_percent"])

st.subheader("📋 Raw Data")
st.dataframe(df)