import streamlit as st
import pandas as pd
import joblib


# ==============================
# Page Configuration
# ==============================

st.set_page_config(
    page_title="Disease Prediction Using Machine Learning",
    page_icon="🩺",
    layout="centered"
)


# ==============================
# Sidebar
# ==============================

st.sidebar.title("Disease Prediction App")

prediction_type = st.sidebar.selectbox(
    "Select Prediction Type",
    ["Diabetes Prediction", "Heart Disease Prediction"]
)

st.sidebar.markdown("---")

st.sidebar.subheader("Project Details")
st.sidebar.write("Machine Learning based healthcare prediction system.")

st.sidebar.write("Models used:")
st.sidebar.write("- Logistic Regression")
st.sidebar.write("- Random Forest")
st.sidebar.write("- Support Vector Machine")

st.sidebar.markdown("---")

st.sidebar.info(
    "This app is created for educational and academic project purposes."
)


# ==============================
# Main Title
# ==============================

st.title("Disease Prediction Using Machine Learning")

st.write(
    "This web application predicts the possibility of Diabetes and Heart Disease "
    "using supervised machine learning models."
)

st.warning(
    "Disclaimer: This is an educational ML project and should not be used as a real medical diagnosis tool."
)


# ==============================
# Diabetes Prediction
# ==============================

if prediction_type == "Diabetes Prediction":

    st.header("Diabetes Prediction")

    with st.expander("About Diabetes Prediction"):
        st.write(
            "This model uses patient medical details such as glucose level, blood pressure, "
            "BMI, insulin level, age, and other health-related values to predict diabetes possibility."
        )

    st.subheader("Enter Patient Details")

    col1, col2 = st.columns(2)

    with col1:
        pregnancies = st.number_input("Pregnancies", min_value=0, max_value=20, value=1)
        glucose = st.number_input("Glucose Level", min_value=0, max_value=250, value=120)
        blood_pressure = st.number_input("Blood Pressure", min_value=0, max_value=150, value=70)
        skin_thickness = st.number_input("Skin Thickness", min_value=0, max_value=100, value=20)

    with col2:
        insulin = st.number_input("Insulin Level", min_value=0, max_value=900, value=80)
        bmi = st.number_input("BMI", min_value=0.0, max_value=70.0, value=25.0)
        dpf = st.number_input("Diabetes Pedigree Function", min_value=0.0, max_value=3.0, value=0.5)
        age = st.number_input("Age", min_value=1, max_value=120, value=30)

    if st.button("Predict Diabetes", use_container_width=True):

        diabetes_model = joblib.load("models/final_diabetes_model.pkl")

        input_data = pd.DataFrame([{
            "Pregnancies": pregnancies,
            "Glucose": glucose,
            "BloodPressure": blood_pressure,
            "SkinThickness": skin_thickness,
            "Insulin": insulin,
            "BMI": bmi,
            "DiabetesPedigreeFunction": dpf,
            "Age": age
        }])

        prediction = diabetes_model.predict(input_data)[0]
        probability = diabetes_model.predict_proba(input_data)[0][1]

        st.subheader("Prediction Result")

        if prediction == 1:
            st.error("High chance of Diabetes")
        else:
            st.success("Low chance of Diabetes")

        st.metric("Diabetes Probability", f"{round(probability * 100, 2)}%")


# ==============================
# Heart Disease Prediction
# ==============================

elif prediction_type == "Heart Disease Prediction":

    st.header("Heart Disease Prediction")

    with st.expander("About Heart Disease Prediction"):
        st.write(
            "This model uses patient medical details such as age, cholesterol, blood pressure, "
            "chest pain type, ECG results, maximum heart rate, and other health-related values "
            "to predict heart disease possibility."
        )

    st.subheader("Enter Patient Details")

    col1, col2 = st.columns(2)

    with col1:
        age = st.number_input("Age", min_value=1, max_value=120, value=45)
        sex = st.selectbox("Sex", [0, 1], format_func=lambda x: "Female" if x == 0 else "Male")
        cp = st.number_input("Chest Pain Type", min_value=0, max_value=4, value=1)
        trestbps = st.number_input("Resting Blood Pressure", min_value=80, max_value=250, value=120)
        chol = st.number_input("Cholesterol", min_value=100, max_value=600, value=200)
        fbs = st.selectbox(
            "Fasting Blood Sugar > 120 mg/dl",
            [0, 1],
            format_func=lambda x: "No" if x == 0 else "Yes"
        )
        restecg = st.number_input("Resting ECG Result", min_value=0, max_value=2, value=1)

    with col2:
        thalach = st.number_input("Maximum Heart Rate Achieved", min_value=60, max_value=250, value=150)
        exang = st.selectbox(
            "Exercise Induced Angina",
            [0, 1],
            format_func=lambda x: "No" if x == 0 else "Yes"
        )
        oldpeak = st.number_input("Oldpeak", min_value=0.0, max_value=10.0, value=1.0)
        slope = st.number_input("Slope", min_value=0, max_value=3, value=1)
        ca = st.number_input("Number of Major Vessels", min_value=0, max_value=4, value=0)
        thal = st.number_input("Thal", min_value=0.0, max_value=7.0, value=3.0)

    if st.button("Predict Heart Disease", use_container_width=True):

        heart_model = joblib.load("models/final_heart_model.pkl")

        input_data = pd.DataFrame([{
            "age": age,
            "sex": sex,
            "cp": cp,
            "trestbps": trestbps,
            "chol": chol,
            "fbs": fbs,
            "restecg": restecg,
            "thalach": thalach,
            "exang": exang,
            "oldpeak": oldpeak,
            "slope": slope,
            "ca": ca,
            "thal": thal
        }])

        prediction = heart_model.predict(input_data)[0]
        probability = heart_model.predict_proba(input_data)[0][1]

        st.subheader("Prediction Result")

        if prediction == 1:
            st.error("High chance of Heart Disease")
        else:
            st.success("Low chance of Heart Disease")

        st.metric("Heart Disease Probability", f"{round(probability * 100, 2)}%")