import streamlit as st
import pandas as pd
from sklearn.tree import DecisionTreeClassifier

# Dataset
data = {
    'fever':[1,1,0,1,0,0,1,0],
    'cough':[1,0,1,1,0,1,0,0],
    'headache':[1,1,0,0,1,0,1,0],
    'fatigue':[1,1,1,0,1,0,1,0],
    'disease':['Flu','Flu','Cold','Flu','Migraine','Cold','Flu','Healthy']
}

df = pd.DataFrame(data)

X = df[['fever','cough','headache','fatigue']]
y = df['disease']

model = DecisionTreeClassifier()
model.fit(X,y)

st.title("AI Disease Prediction System")

st.write("Select your symptoms")

fever = st.selectbox("Fever", [0,1])
cough = st.selectbox("Cough", [0,1])
headache = st.selectbox("Headache", [0,1])
fatigue = st.selectbox("Fatigue", [0,1])

if st.button("Predict Disease"):
    prediction = model.predict([[fever,cough,headache,fatigue]])
    st.success(f"Predicted Disease: {prediction[0]}")