from pathlib import Path

import joblib
import pandas as pd
import streamlit as st
import streamlit as st


st.set_page_config(
    page_title="India GDP Outlook",
    page_icon="📈",
    layout="centered",
)

st.markdown(
    """
    <style>
    [data-testid="stAppViewContainer"] {
        background:
            radial-gradient(ellipse at 85% 4%, #d9f3ee 0, transparent 34%),
            linear-gradient(145deg, #f6f9fc 0%, #edf4f8 100%);
    }
    [data-testid="stHeader"] { background: transparent; }
    .block-container { max-width: 860px; padding-top: 2.5rem; }
    .hero {
        padding: 2.2rem 2.4rem;
        border: 1px solid rgba(255,255,255,.55);
        border-radius: 24px;
        color: #f5fbff;
        background: linear-gradient(120deg, #102d46 0%, #176b70 100%);
        box-shadow: 0 18px 48px rgba(24, 57, 78, .16);
        margin-bottom: 1.5rem;
    }
    .hero-tag {
        color: #9de1d0;
        font-size: .75rem;
        font-weight: 700;
        letter-spacing: .16em;
        text-transform: uppercase;
    }
    .hero h1 { margin: .55rem 0 .45rem; font-size: 2.25rem; }
    .hero p { margin: 0; color: #d3e6ee; font-size: 1rem; }
    div[data-testid="stMetric"] {
        padding: 1.2rem 1.4rem;
        border: 1px solid #dce8ed;
        border-radius: 18px;
        background: rgba(255,255,255,.82);
        box-shadow: 0 8px 24px rgba(24, 57, 78, .06);
    }
    .note {
        padding: 1rem 1.1rem;
        border-left: 4px solid #3a9c8b;
        border-radius: 8px;
        background: rgba(255,255,255,.68);
        color: #405466;
        font-size: .9rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

st.markdown(
    """
    <section class="hero">
        <div class="hero-tag">India · Economic outlook</div>
        <h1>GDP trend estimator</h1>
        <p>Explore a year-based estimate from your trained linear regression model.</p>
    </section>
    """,
    unsafe_allow_html=True,
)

model_path = Path(__file__).with_name("economyr.pkl")
if not model_path.is_file():
    st.error(f"Model file not found: {model_path.name}. Run Training.py first.")
    st.stop()

model = joblib.load(model_path)

st.subheader("Choose a year")
year = st.number_input(
    "Year to estimate",
    min_value=1900,
    max_value=2100,
    value=2027,
    step=1,
)

if st.button("Estimate GDP", type="primary", use_container_width=True):
    estimate = float(model.predict(pd.DataFrame({"year": [int(year)]})).ravel()[0])
    st.success(f"Estimate for {int(year)}")
    st.metric(
        label="Estimated GDP (USD)",
        value=f"${estimate / 1_000_000_000_000:,.2f} trillion",
        delta=f"${estimate:,.0f}",
        delta_description="full estimate",
    )

st.markdown(
    """
    <div class="note">
        This is a trend-based model estimate, not an official forecast. Predictions
        become less reliable when extrapolated beyond the years in the training data.
    </div>
    """,
    unsafe_allow_html=True,
)
