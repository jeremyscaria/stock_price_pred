"""Small Streamlit view of the shared stock-price evaluation."""

import streamlit as st

from stock_prediction import TICKERS, evaluation_figure, evaluate_ticker


st.set_page_config(page_title="Historical stock-price comparison", layout="wide")
st.title("Historical next-close model comparison")
st.caption(
    "This project uses precomputed historical features and does not refresh market data. "
    "Results are educational and are not investment advice."
)

ticker = st.selectbox("Ticker", TICKERS)
with st.spinner(f"Evaluating {ticker} on chronological data..."):
    result = evaluate_ticker(ticker)

st.subheader(result.forecast_status)
st.write(f"Input date: **{result.forecast_input_date.date()}** — {result.forecast_note}")
st.metric("Validation-selected estimate", f"{result.forecast_estimate:.3f}")
st.metric("Persistence estimate", f"{result.persistence_estimate:.3f}")

left, right = st.columns(2)
with left:
    st.subheader("Validation metrics")
    st.caption("Used to select which model would be preferred before the final test window.")
    st.dataframe(result.validation_metrics, hide_index=True, width="stretch")
with right:
    st.subheader("Held-out test metrics")
    st.caption("All models and the persistence baseline use the same final dates.")
    st.dataframe(result.test_metrics, hide_index=True, width="stretch")

st.subheader("Held-out predictions")
st.pyplot(evaluation_figure(result), width="stretch")
