import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.datasets import fetch_california_housing
from sklearn.linear_model import LinearRegression,Ridge,Lasso
from sklearn.preprocessing import PolynomialFeatures
from sklearn.metrics import mean_squared_error
from sklearn.model_selection import train_test_split
data = fetch_california_housing(as_frame = True)
df = data.frame 

X = df[['MedInc']]
y = df[['MedHouseVal']]

poly = PolynomialFeatures(degree=2,include_bias=True)
X_poly = poly.fit_transform(X)

X_train, X_test,y_train, y_test = train_test_split(X_poly, y, test_size=0.2, random_state=42)

ridge_model = Ridge(alpha=1)
ridge_model.fit(X_train,y_train)
ridge_prediction = ridge_model.predict(X_test)

lasso_model = Lasso(alpha = 0.1)
lasso_model.fit(X_train,y_train)
lasso_prediction = lasso_model.predict(X_test)

ridge_mse = mean_squared_error(y_test, ridge_prediction)
print("Ridge Regression MSE:", ridge_mse)

lasso_mse = mean_squared_error(y_test, lasso_prediction)
print("Lasso Regression MSE:", lasso_mse) 
plt.figure(figsize=(10,6))
plt.scatter(X_test[:, 1], y_test, color="blue", label="Actual Data", alpha=0.5)
plt.scatter(X_test[:, 1], ridge_prediction, color="green", label="Ridge Predictions", alpha=0.5)
plt.scatter(X_test[:, 1], lasso_prediction, color="orange", label="Lasso Predictions", alpha=0.5)
plt.title("Ridge vs Lasso Regression")
plt.xlabel("Median Income (Transformed)")
plt.ylabel("Median House Value in California")
plt. legend()
plt. show()

