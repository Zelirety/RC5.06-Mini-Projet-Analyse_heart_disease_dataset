import pandas as pd
import matplotlib.pyplot as plt
# from sklearn.linear_model import LinearRegression
# from sklearn.metrics import mean_squared_error, r2_score

class LinearRegression:
    def __init__(self):
        self.m = None
        self.b = None
            
    def fit(self,X_train,y_train):
        num = 0
        den = 0
        for i in range(X_train.shape[0]):    
            num = num + ((X_train[i] - X_train.mean())*(y_train[i] - y_train.mean()))
            den = den + ((X_train[i] - X_train.mean())*(X_train[i] - X_train.mean()))
        self.m = num/den
        self.b = y_train.mean() - (self.m * X_train.mean())
        print(self.m)
        print(self.b)       
    
    def predict(self,X_test):
        print(X_test)
        return self.m * X_test + self.b

# Charger le CSV
data = pd.read_csv("data/heart.csv")
data = data.sort_values("age")


X = data[["age"]]
y = data[" thalach"]

model = LinearRegression()
model.fit(X, y)

y_prediction = model.predict(X)
model.score(X, y)

print("R² :", model.score(X, y))
print("MSE :", ((y - y_prediction) ** 2).mean())

plt.scatter(X, y, label="heart_disease_dataset")
plt.plot(X, y_prediction, color="red", label="Régression linéaire")
plt.title("Régression linéaire entre age et thalach")
plt.xlabel("age")
plt.ylabel("thalach")
plt.legend()
plt.show()
