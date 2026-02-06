import pandas as pd
import numpy as np
import streamlit as st
import warnings
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score, mean_squared_error

warnings.filterwarnings("ignore")

st.title("Wine Quality Prediction")
@st.cache_data
def train_lr():
    df = pd.read_csv("winequality-red.csv")


    df["quality"] = np.where(df["quality"] == 3, 4, df["quality"])
    df["quality"] = np.where(df["quality"] == 8, 7, df["quality"])

    X = df.drop(columns=["quality"])
    y = df["quality"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=88
    )
    
    lr = LinearRegression()
    lr.fit(X_train, y_train)

    y_pred = lr.predict(X_test)

    return lr, y_test, y_pred   


lr, y_test, y_pred = train_lr()

st.write("Intercept:", lr.intercept_)
st.write("Coefficients:", lr.coef_)

