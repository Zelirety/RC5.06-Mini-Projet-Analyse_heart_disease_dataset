from utils import polynomial_kernel,linear_kernel,plot_decision_boundary,rbf_kernel
from model import SVM,LinearRegression,knn
import numpy as np
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA

def runSVM(X_train,X_test,y_train,y_test):

    # Train SVM with different kernels
    print("Training SVM with Linear Kernel...")
    svm_linear = SVM(kernel=linear_kernel, C=1.0)
    svm_linear.fit(X_train, y_train)
    accuracy = svm_linear.score(X_test, y_test)
    plot_decision_boundary(svm_linear, X_train, y_train, f'Accuracy: {accuracy:.2f}', 'Linear')

    print("Training SVM with Polynomial Kernel...")
    svm_poly = SVM(kernel=lambda x, y: polynomial_kernel(x, y, degree=3), C=1.0)
    svm_poly.fit(X_train, y_train)
    accuracy = svm_poly.score(X_test, y_test)
    plot_decision_boundary(svm_poly, X_train, y_train, f'Accuracy: {accuracy:.2f}', 'Polynomial')

    print("Training SVM with RBF Kernel...")
    svm_rbf = SVM(kernel=lambda x, y: rbf_kernel(x, y, gamma=0.5), C=1.0)
    svm_rbf.fit(X_train, y_train)
    accuracy = svm_rbf.score(X_test, y_test)
    plot_decision_boundary(svm_rbf, X_train, y_train, f'Accuracy: {accuracy:.2f}', 'RBF')

def runLR(X,y):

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

def runKNN(data_train,data_test):

    scores = {}
    for k in range(1, 21):
        tp = [] 

        for id, elt in data_test.iterrows():
            pred = knn(
                data_train.iloc[:, :-1], data_train.iloc[:, -1], elt.iloc[:-1], k
            )
            tp.append(elt.iloc[-1] == pred)

        scores[k] = sum(tp) / len(tp)

    print(scores)

    # --- Visualisation de la courbe ---
    plt.figure(figsize=(8, 4))
    plt.plot(list(scores.keys()), list(scores.values()), marker="o", linewidth=2)
    plt.title("Précision du k-NN selon la valeur de k")
    plt.xlabel("Nombre de voisins (k)")
    plt.ylabel("Précision (Accuracy)")
    plt.xticks(range(1, 20))
    plt.grid(True, linestyle="--", alpha=0.5)
    plt.show()

def runPCA(data):
    #affichage avec PCA
    X = data.drop(columns=["13"])
    y = data["13"]

    pca = PCA(n_components=2)
    X_pca = pca.fit_transform(X)

    plt.figure(figsize=(8, 6))
    plt.scatter(X_pca[:, 0], X_pca[:, 1], c=y, cmap="coolwarm", alpha=0.7)

    plt.xlabel("Composante principale 1")
    plt.ylabel("Composante principale 2")
    plt.title("Projection PCA - Heart Disease Dataset")
    plt.colorbar(label="Présence d'une maladie cardiaque")
    plt.show()