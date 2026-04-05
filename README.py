import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.datasets import fetch_california_housing
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import PolynomialFeatures
from sklearn.metrics import mean_squared_error

data = fetch_california_housing(as_frame = True)
df = data.frame 

X = df[['MedInc']]
y = df[['MedHouseVal']]

poly = PolynomialFeatures(degree=2,include_bias=True)
X_poly = poly.fit_transform(X)

model = LinearRegression()
model.fit(X_poly,y)

y_pre = model.predict(X_poly)

plt.figure(figsize=(10,6))
plt.scatter(X,y,color="blue",label="Actual Data", alpha=0.5)
plt.scatter(X,y_pre,color="red",label="Predicted Data", alpha=0.5)
plt.title("Polynomial Regression for California Housing")
plt.xlabel("Median Income in California")
plt.ylabel("Median House Value in California")
plt.legend()
plt.show()


mse = mean_squared_error(y,y_pre)
print("Mean Squared Error(MSE): ",mse)