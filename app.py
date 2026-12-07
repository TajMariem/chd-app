
import streamlit as st
import pandas as pd
import joblib

def clean_text(X):
    X = X.copy()
    X["famhist"] = X["famhist"].str.strip().str.lower()
    return X

model = joblib.load("Model.pkl")

st.title("Prédiction du risque de maladie cardiaque")

sbp = st.number_input("sbp", value=130.0)
tobacco = st.number_input("tobacco", value=2.0)
ldl = st.number_input("ldl", value=4.5)
adiposity = st.number_input("adiposity", value=25.0)
famhist = st.selectbox("famhist", ["Present", "Absent"])
typea = st.number_input("typea", value=50.0)
obesity = st.number_input("obesity", value=26.0)
alcohol = st.number_input("alcohol", value=10.0)
age = st.number_input("age", value=45.0)

if st.button("Prédire"):
    nouveau = pd.DataFrame([{
        "sbp": sbp,
        "tobacco": tobacco,
        "ldl": ldl,
        "adiposity": adiposity,
        "famhist": famhist,
        "typea": typea,
        "obesity": obesity,
        "alcohol": alcohol,
        "age": age
    }])

    pred = model.predict(nouveau)[0]
    proba = model.predict_proba(nouveau)[0][1]

    if pred == 1:
        st.error("Risque de maladie cardiaque")
    else:
        st.success("Pas de risque détecté")
    st.write("Probabilité de maladie :", round(proba, 3))
