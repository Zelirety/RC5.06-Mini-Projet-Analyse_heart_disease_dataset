
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt


class LinearRegression:
    def __init__(self):
        self.m = None
        self.b = None

    def fit(self, X_train, y_train):
        X_train = np.array(X_train).flatten()
        y_train = np.array(y_train)

        x_mean = X_train.mean()
        y_mean = y_train.mean()

        num = 0
        den = 0

        for i in range(len(X_train)):
            num += (X_train[i] - x_mean) * (y_train[i] - y_mean)
            den += (X_train[i] - x_mean) ** 2

        self.m = num / den
        self.b = y_mean - (self.m * x_mean)

        print("Slope (m):", self.m)
        print("Intercept (b):", self.b)

    def predict(self, X_test):
        X_test = np.array(X_test).flatten()
        return self.m * X_test + self.b

    def score(self, X_test, y_test):
        y_test = np.array(y_test)
        y_prediction = self.predict(X_test)

        ss_res = np.sum((y_test - y_prediction) ** 2)
        ss_tot = np.sum((y_test - y_test.mean()) ** 2)

        return 1 - (ss_res / ss_tot)

def run_regression():
    # Load CSV
    data = pd.read_csv("data/heart.csv")

    # Remove spaces from column names
    data.columns = data.columns.str.strip()

    # Sort by age
    data = data.sort_values("age")

    # Select features and target
    X = data["age"].values
    y = data["thalach"].values

    # Create and train model
    model = LinearRegression()
    model.fit(X, y)

    # Predictions
    y_prediction = model.predict(X)

    # Evaluation
    print("R² :", model.score(X, y))
    print("MSE :", np.mean((y - y_prediction) ** 2))

    # Plot
    plt.scatter(X, y, label="Heart disease dataset")
    plt.plot(X, y_prediction, color="red", label="Linear Regression")

    plt.title("Linear Regression between age and thalach")
    plt.xlabel("Age")
    plt.ylabel("Maximum heart rate (thalach)")
    plt.legend()
    plt.show()

if __name__ == "__main__":
    run_regression()
