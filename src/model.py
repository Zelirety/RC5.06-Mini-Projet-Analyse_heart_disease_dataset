import numpy as np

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

def arbre_decision(data):
    if data["oldpeak"] <= 1:
        if data["thalach"] > 150:
            return 1
        else:
            return 0

    else:
        if data["exang"] == 1:
            return 0
        else:
            return 1


def stats_descripitves(data):
    return data.describe()