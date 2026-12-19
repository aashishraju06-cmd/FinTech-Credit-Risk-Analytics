"""Simple Streamlit view of the synthetic credit-risk baseline."""
import streamlit as st

from model import evaluate, load_rows

st.set_page_config(page_title="Credit Risk Analytics", layout="wide")
st.title("FinTech Credit Risk Analytics")
st.caption("Synthetic, educational dataset • not suitable for lending or eligibility decisions.")
x, y = load_rows()
metrics = evaluate()
default_rate = sum(y) / len(y)
st.write(f"Dataset: {len(y):,} synthetic applications; default rate: {default_rate:.1%}.")
columns = st.columns(3)
columns[0].metric("Accuracy", f"{metrics['accuracy']:.1%}")
columns[1].metric("Precision", f"{metrics['precision']:.1%}")
columns[2].metric("Recall", f"{metrics['recall']:.1%}")
st.bar_chart({"Non-default": y.count(0), "Default": y.count(1)})
st.subheader("Model scope")
st.write("A small logistic-regression baseline uses income, debt-to-income, credit score, late-payment count, and requested loan amount. The evaluation uses a reproducible random 80/20 split.")
st.warning("All records are generated for this demo. The model is not validated for real-world lending, fairness, calibration, or regulatory use.")
