# Streamlit app for DemandCast
# Run with: streamlit run app.py

import pandas as pd
import streamlit as st

from train import SKUS, MAX_HORIZON, train_model, forecast

st.set_page_config(page_title="DemandCast", page_icon="📦")
st.title("📦 DemandCast")
st.write("Demand forecast for the next 14 days (trained on sample data)")


@st.cache_resource
def load_model():
    return train_model()


with st.spinner("Training model, this can take a minute..."):
    data = load_model()

r = data["results"]
col1, col2, col3 = st.columns(3)
col1.metric("Forecast error (WMAPE)", f"{r['wmape'] * 100:.1f}%")
col2.metric("Better than last-week baseline", f"{r['improvement'] * 100:.0f}%")
col3.metric("Actual inside range", f"{r['inside_range'] * 100:.0f}%")
st.write("Model used:", data["name"])

st.subheader("Forecast")
sku = st.selectbox("Product", SKUS)
promo_days = st.multiselect("Days with a promotion (1 = tomorrow)", list(range(1, MAX_HORIZON + 1)))

result = forecast(data, sku, promo_days)
history = data["history"]
recent = history[history["sku"] == sku].set_index("date")["sales"].tail(45)

chart = pd.DataFrame({"actual": recent})
chart = chart.join(result[["forecast", "low", "high"]], how="outer")
st.line_chart(chart)
st.caption(f"The low and high lines are a range where sales landed {r['inside_range'] * 100:.0f}% of the time in testing.")

st.subheader("Stock planning")
lead = st.slider("Days until the next delivery arrives", 1, MAX_HORIZON, 7)
expected = result["forecast"].head(lead).sum()
safe = result["high"].head(lead).sum()
a, b = st.columns(2)
a.metric("Expected sales", f"{expected:.0f} units")
b.metric("Stock to keep (safe side)", f"{safe:.0f} units")

st.subheader("Table")
st.dataframe(result)

st.subheader("What the model looks at")
st.bar_chart(data["importance"])

st.subheader("Error by days ahead")
st.line_chart(pd.Series(r["by_horizon"]))
