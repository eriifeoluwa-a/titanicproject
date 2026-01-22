import streamlit as st
import numpy as np
import joblib
import os

# Page setup
st.set_page_config(page_title="Titanic Survival", layout="centered")

# Asset paths
MDL = os.path.join('model', 'titanic_survival_model.pkl')
SCL = os.path.join('model', 'scaler.pkl')

@st.cache_resource
def get_model_resources():
    mdl = joblib.load(MDL)
    scl = joblib.load(SCL)
    return mdl, scl

# Load resources
try:
    classifier, scaler = get_model_resources()
except Exception as err:
    st.error(f"Failed to load assets: {err}")
    classifier, scaler = None, None

st.title("🚢 Titanic Prediction App")
st.write("Please provide passenger info to check survival status.")

# Form
with st.form("my_form"):
    left, right = st.columns(2)
    
    with left:
        p_class = st.selectbox("Class", [1, 2, 3], help="1=1st, 2=2nd, 3=3rd")
        gender = st.radio("Gender", ["Female", "Male"])
        age_val = st.number_input("Age", 0, 100, 30)
        
    with right:
        sib_sp = st.number_input("Siblings/Spouses", 0, 10, 0)
        ticket_val = st.number_input("Fare ($)", 0.0, None, 32.0)
    
    run_pred = st.form_submit_button("Predict")

if run_pred and classifier and scaler:
    # process input
    sex_val = 1 if gender == "Male" else 0
    row = np.array([[p_class, sex_val, age_val, sib_sp, ticket_val]])
    
    # predict
    row_scaled = scaler.transform(row)
    outcome = classifier.predict(row_scaled)
    
    # result
    if outcome[0] == 1:
        st.success("Passenger likely **Survived**.")
    else:
        st.error("Passenger likely **Did Not Survive**.")
