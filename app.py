import streamlit as st
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

from src.predict import predict
from src.genai import generate_tips
from src.explain import explain_prediction, get_shap_values_for_plot

st.set_page_config(
    page_title="Carbon Footprint AI",
    page_icon="🌍",
    layout="wide"
)

st.title("🌍 Personalized Carbon Footprint AI")
st.markdown("### Enter your lifestyle details to calculate carbon emission")

st.warning("⚠️ Fill all details and click 'Predict Carbon Footprint'")

data = {}

# ---------------- LIFESTYLE ----------------

st.header("👤 Lifestyle")

col1, col2, col3 = st.columns(3)

with col1:
    data["Body Type"] = st.selectbox(
        "Body Type", ["normal", "overweight", "obese"]
    )
    data["Sex"] = st.selectbox(
        "Sex", ["male", "female"]
    )
    data["Diet"] = st.selectbox(
        "Diet", ["vegan", "vegetarian", "omnivore"]
    )

with col2:
    data["Social Activity"] = st.selectbox(
        "Social Activity",
        ["low", "medium", "high"]
    )
    data["How Often Shower"] = st.selectbox(
        "Shower",
        ["daily", "twice", "rare"]
    )
    data["How Many New Clothes Monthly"] = st.number_input(
        "New clothes monthly", 0, 50
    )

with col3:
    data["Monthly Grocery Bill"] = st.number_input(
        "Monthly Grocery Bill", 0, 20000
    )
    data["How Long TV PC Daily Hour"] = st.number_input(
        "TV/PC hours", 0, 24
    )
    data["How Long Internet Daily Hour"] = st.number_input(
        "Internet hours", 0, 24
    )

# ---------------- TRANSPORT ----------------

st.header("🚗 Transport")

col1, col2, col3 = st.columns(3)

with col1:
    data["Transport"] = st.selectbox(
        "Transport", ["car", "public", "bike", "walk"]
    )

with col2:
    data["Vehicle Type"] = st.selectbox(
        "Vehicle Type", ["petrol", "diesel", "electric", "none"]
    )

with col3:
    data["Vehicle Monthly Distance Km"] = st.number_input(
        "Vehicle km monthly", 0, 20000
    )

data["Frequency of Traveling by Air"] = st.selectbox(
    "Air travel",
    ["never", "rarely", "frequently"]
)

# ---------------- ENERGY ----------------

st.header("⚡ Energy")

col1, col2, col3 = st.columns(3)

with col1:
    data["Energy efficiency"] = st.selectbox(
        "Energy efficiency",
        ["low", "medium", "high"]
    )

with col2:
    data["Cooking_With"] = st.selectbox(
        "Cooking",
        ["gas", "electric", "wood"]
    )

with col3:
    data["Heating Energy Source"] = st.selectbox(
        "Heating",
        ["electric", "gas", "none"]
    )

# ---------------- WASTE ----------------

st.header("🗑 Waste")

col1, col2, col3 = st.columns(3)

with col1:
    data["Waste Bag Weekly Count"] = st.number_input(
        "Waste bags per week", 0, 50
    )

with col2:
    data["Waste Bag Size"] = st.selectbox(
        "Waste size",
        ["small", "medium", "large"]
    )

with col3:
    data["Recycling"] = st.selectbox(
        "Recycling",
        ["yes", "no"]
    )

st.divider()

# ---------------- BUTTON ----------------

predict_clicked = st.button("🚀 Predict Carbon Footprint", use_container_width=True)

if predict_clicked:

    with st.spinner("Calculating carbon footprint..."):

        emission = predict(data)

        st.success(f"🌍 Carbon Emission: {emission:.2f}")

        tips = generate_tips(data, emission)

        st.info("🤖 AI Suggestions")
        st.write(tips)

        # ---------------- SHAP TEXT ----------------

        st.subheader("📊 Feature Impact (Why this emission?)")

        explanation = explain_prediction(data)

        sorted_features = sorted(
            explanation.items(),
            key=lambda x: abs(x[1]),
            reverse=True
        )

        for feature, value in sorted_features[:5]:
            if value > 0:
                st.write(f"🔺 {feature}: +{value:.2f}")
            else:
                st.write(f"🔻 {feature}: {value:.2f}")

        st.caption("Note: Feature impacts are based on model learning and may differ from real-world expectations.")

        # ---------------- SHAP GRAPH ----------------

        st.subheader("📊 Visual Explanation")

        cols, vals = get_shap_values_for_plot(data)

        sorted_data = sorted(
            zip(cols, vals),
            key=lambda x: abs(x[1]),
            reverse=True
        )[:5]

        features = [x[0] for x in sorted_data]
        values = [x[1] for x in sorted_data]

        # 🔥 COLOR LOGIC
        colors = ["red" if v > 0 else "green" for v in values]

        fig, ax = plt.subplots()

        ax.barh(features, values, color=colors)

        ax.set_xlabel("Impact on Carbon Emission")
        ax.set_title("Top Feature Contributions")

        ax.invert_yaxis()

        # 🔥 LEGEND
        red_patch = mpatches.Patch(color='red', label='Increase Emission')
        green_patch = mpatches.Patch(color='green', label='Reduce Emission')
        ax.legend(handles=[red_patch, green_patch])

        st.pyplot(fig)