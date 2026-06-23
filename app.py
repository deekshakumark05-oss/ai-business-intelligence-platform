import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import joblib

# -----------------------------------
# PAGE CONFIG
# -----------------------------------

st.set_page_config(
    page_title="AI Business Intelligence Platform",
    page_icon="🧠",
    layout="wide"
)

# -----------------------------------
# CUSTOM CSS
# -----------------------------------

st.markdown("""
<style>

.main {
    background-color: #0E1117;
    color: white;
}

h1, h2, h3 {
    color: #00FFE0;
}

.stButton>button {
    background-color: #00FFE0;
    color: black;
    border-radius: 10px;
    height: 3em;
    width: 100%;
    font-weight: bold;
}

.kpi-card {
    background-color: #1E1E1E;
    padding: 20px;
    border-radius: 15px;
    text-align: center;
    color: white;
    box-shadow: 0px 0px 15px rgba(0,255,224,0.4);
}

</style>
""", unsafe_allow_html=True)

# -----------------------------------
# LOAD MODEL
# -----------------------------------

model = joblib.load("sales_model.pkl")

# -----------------------------------
# LOAD DATASET
# -----------------------------------

df = pd.read_csv("Superstore.csv", encoding='latin-1')

# -----------------------------------
# TITLE
# -----------------------------------

st.title("🧠 AI-Powered Strategic Business Intelligence Platform")

st.write("""
An advanced AI + ML system for Sales Prediction, Business Analytics,
AI Reasoning, NLP Queries, Simulations and Visual Storytelling.
""")

# -----------------------------------
# SIDEBAR
# -----------------------------------

st.sidebar.header("📊 Business Parameters")

quantity = st.sidebar.slider("Quantity", 1, 20, 5)

discount = st.sidebar.slider("Discount", 0.0, 1.0, 0.2)

profit = st.sidebar.slider("Profit", -500, 5000, 200)

# -----------------------------------
# KPI CARDS
# -----------------------------------

col1, col2, col3 = st.columns(3)

with col1:
    st.markdown(f"""
    <div class="kpi-card">
    <h3>Total Records</h3>
    <h2>{len(df)}</h2>
    </div>
    """, unsafe_allow_html=True)

with col2:
    st.markdown(f"""
    <div class="kpi-card">
    <h3>Average Sales</h3>
    <h2>₹ {round(df['Sales'].mean(),2)}</h2>
    </div>
    """, unsafe_allow_html=True)

with col3:
    st.markdown(f"""
    <div class="kpi-card">
    <h3>Average Profit</h3>
    <h2>₹ {round(df['Profit'].mean(),2)}</h2>
    </div>
    """, unsafe_allow_html=True)

st.write("")

# -----------------------------------
# TABS
# -----------------------------------

tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "📈 Prediction",
    "🧠 AI Reasoning",
    "💬 NLP Query",
    "📊 Visualization",
    "🎨 Storytelling"
])

# -----------------------------------
# TAB 1 — PREDICTION
# -----------------------------------

with tab1:

    st.subheader("📈 Sales Prediction Engine")

    if st.button("Predict Sales"):

        input_data = np.array([[quantity, discount, profit]])

        prediction = model.predict(input_data)

        predicted_sales = prediction[0]

        st.success(f"Predicted Sales: ₹ {predicted_sales:.2f}")

        st.metric(
            label="Predicted Business Growth",
            value=f"₹ {round(predicted_sales,2)}"
        )

# -----------------------------------
# TAB 2 — AI REASONING
# -----------------------------------

with tab2:

    st.subheader("🧠 AI Business Reasoning")

    if profit > 1000:

        st.info("""
        AI analysis indicates strong profitability and positive business growth.
        Current pricing and sales strategy appear effective.
        Expansion opportunities may improve future performance.
        """)

    elif discount > 0.5:

        st.warning("""
        High discount rates may increase customer engagement temporarily,
        but long-term profitability could decrease.
        A balanced pricing strategy is recommended.
        """)

    else:

        st.write("""
        Business trends appear moderately stable.
        AI recommends monitoring regional sales and customer demand patterns.
        """)

# -----------------------------------
# TAB 3 — NLP QUERY SYSTEM
# -----------------------------------

with tab3:

    st.subheader("💬 NLP Business Query System")

    query = st.text_input("Ask your business question")

    if st.button("Get AI Insight"):

        if "sales" in query.lower():

            st.success("""
            Technology and Office Supplies categories show higher sales trends.
            """)

        elif "profit" in query.lower():

            st.success("""
            Profit trends are stronger in high-demand product regions.
            """)

        elif "discount" in query.lower():

            st.success("""
            Higher discounts improve sales volume but may reduce profit margins.
            """)

        else:

            st.info("""
            AI recommends analyzing customer behavior and future market trends.
            """)

# -----------------------------------
# TAB 4 — VISUALIZATION
# -----------------------------------

with tab4:

    st.subheader("📊 Business Data Visualization")

    fig, ax = plt.subplots(figsize=(10,5))

    sns.histplot(df['Sales'], bins=30, kde=True, ax=ax)

    ax.set_title("Sales Distribution")

    st.pyplot(fig)

    st.write("Sales distribution visualization generated using Seaborn.")

# -----------------------------------
# TAB 5 — VISUAL STORYTELLING
# -----------------------------------

with tab5:

    st.subheader("🎨 AI Visual Storytelling")

    st.write("""
    AI-generated futuristic business visualization prompts.
    """)

    story_prompt = """
    Futuristic AI-powered business dashboard showing increasing sales trends,
    digital analytics, strategic market growth, business intelligence visualization,
    cyberpunk corporate environment, cinematic lighting, ultra realistic.
    """

    st.code(story_prompt)

    st.success("""
    Copy this prompt into MidJourney / DALL·E / Leonardo AI
    to generate futuristic business visuals.
    """)

    st.image(
        "https://images.unsplash.com/photo-1551288049-bebda4e38f71",
        caption="AI Business Intelligence Visualization",
        use_container_width=True
    )

# -----------------------------------
# FOOTER
# -----------------------------------

st.write("---")

st.write("""
Machine Learning  
AI Business Reasoning  
NLP Query Interaction  
What-If Simulation  
Strategic Business Analytics  
""")