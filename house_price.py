import streamlit as st
import pandas as pd
import joblib
import matplotlib.pyplot as plt
import seaborn as sns

# Load trained model
model = joblib.load("house_price_model.pkl")

# Load dataset for EDA
@st.cache_data
def load_data():
    df = pd.read_csv(r"C:\\sachin\\Python\\Daily Project\\house price\\Housing.csv")
    return df

# Set up Streamlit page
st.set_page_config(page_title="🏡 House Price Predictor", layout="wide")
st.title("🏠 House Price Prediction App")
st.markdown("""
Welcome to the interactive **House Price Prediction** web app!
Use the sidebar to explore the data, run predictions, and learn about the project.
""")

# Sidebar Navigation
menu = st.sidebar.radio("Navigation", ["🏡 Introduction", "📊 Data Analysis", "💰 Predict Price", "🧑‍💼 About Me"])

# Load data
df = load_data()

# ------------------------------------
# 🏡 Introduction
# ------------------------------------
if menu == "🏡 Introduction":
    st.header("🔍 Project Overview")
    st.markdown("""
    This project focuses on predicting **house prices** based on various features such as area, location attributes, and amenities.

    **Project Goals:**
    - Understand housing features impacting price
    - Build regression models (Linear, Ridge, Lasso, Random Forest)
    - Deploy with an intuitive user interface

    📌 **Dataset Source:** Custom Housing dataset with attributes like:
    - `area`, `bedrooms`, `bathrooms`, `mainroad`, `guestroom`, etc.
    
    🤖 **Technologies Used:**
    - Python, Pandas, Seaborn, scikit-learn, Streamlit
    """)

# ------------------------------------
# 📊 Data Analysis
# ------------------------------------
elif menu == "📊 Data Analysis":
    st.header("📈 Exploratory Data Analysis")
    st.subheader("🔢 Basic Info")
    st.write(df.describe())

    st.subheader("🧼 Missing Values")
    st.write(df.isnull().sum())

    st.subheader("📦 Boxplot of Numeric Features")
    numeric_cols = df.select_dtypes(include='number')
    fig, ax = plt.subplots(figsize=(12, 5))
    sns.boxplot(data=numeric_cols, ax=ax)
    plt.xticks(rotation=45)
    st.pyplot(fig)

    st.subheader("📌 Correlation Heatmap")
    fig, ax = plt.subplots(figsize=(10, 6))
    sns.heatmap(numeric_cols.corr(), annot=True, cmap="coolwarm", ax=ax)
    st.pyplot(fig)

# ------------------------------------
# 💰 House Price Prediction
# ------------------------------------
elif menu == "💰 Predict Price":
    st.header("💸 Predict House Price")
    st.markdown("Enter the house features below to get an estimated price.")

    # User input fields
    col1, col2, col3 = st.columns(3)

    area = col1.slider("Area (in sqft)", 500, 10000, step=100)
    bedrooms = col2.selectbox("Bedrooms", [1, 2, 3, 4, 5])
    bathrooms = col3.selectbox("Bathrooms", [1, 2, 3, 4])

    stories = col1.selectbox("Stories", [1, 2, 3, 4])
    mainroad = col2.radio("Main Road Access", ["Yes", "No"])
    guestroom = col3.radio("Guest Room", ["Yes", "No"])

    basement = col1.radio("Basement", ["Yes", "No"])
    hotwaterheating = col2.radio("Hot Water Heating", ["Yes", "No"])
    airconditioning = col3.radio("Air Conditioning", ["Yes", "No"])

    parking = col1.selectbox("Parking", [0, 1, 2, 3])
    prefarea = col2.radio("Preferred Area", ["Yes", "No"])
    furnishingstatus = col3.selectbox("Furnishing Status", ["Unfurnished", "Semi-furnished", "Furnished"])

    # Label encoding like training phase
    label_dict = {"Yes": 1, "No": 0, "Unfurnished": 0, "Semi-furnished": 1, "Furnished": 2}
    input_data = pd.DataFrame({
        'area': [area],
        'bedrooms': [bedrooms],
        'bathrooms': [bathrooms],
        'stories': [stories],
        'mainroad': [label_dict[mainroad]],
        'guestroom': [label_dict[guestroom]],
        'basement': [label_dict[basement]],
        'hotwaterheating': [label_dict[hotwaterheating]],
        'airconditioning': [label_dict[airconditioning]],
        'parking': [parking],
        'prefarea': [label_dict[prefarea]],
        'furnishingstatus': [label_dict[furnishingstatus]]
    })

    if st.button("Predict Price 💰"):
        prediction = model.predict(input_data)[0]
        st.success(f"🏠 Estimated House Price: ₹ {prediction:,.2f}")

# ------------------------------------
# 👨‍💼 About Me
# ------------------------------------
elif menu == "🧑‍💼 About Me":
    st.header("👨‍💼 Meet the Creator")
    st.markdown("""
    - **Name**: Sachin Hembram  
    - 🎓 Passionate about Machine Learning and AI  
    - 💼 Aspiring Data Scientist  
    - 📫 Reach me at: `your_email@example.com`  
    - 🔗 GitHub: [github.com/yourprofile](https://github.com/yourprofile)  
    - 📘 LinkedIn: [linkedin.com/in/yourprofile](https://linkedin.com/in/yourprofile)
    
    🌟 _"Turning data into decisions."_
    """)
    st.image("https://cdn.pixabay.com/photo/2015/10/05/22/37/blank-profile-picture-973460_960_720.png", width=150)
    st.caption("Made with ❤️ using Streamlit")
