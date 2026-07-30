import streamlit as st
import joblib

model = joblib.load("best_model.pkl")

flowers = [
    "Setosa",
    "Versicolor",
    "Virginica"
]

st.title("🌸 Iris Flower Prediction")

sl = st.number_input("Sepal Length (cm)", value=5.1)
sw = st.number_input("Sepal Width (cm)", value=3.5)
pl = st.number_input("Petal Length (cm)", value=1.4)
pw = st.number_input("Petal Width (cm)", value=0.2)

if st.button("Predict"):
    prediction = model.predict([[sl, sw, pl, pw]])
    st.success("Predicted Flower: " + flowers[prediction[0]])