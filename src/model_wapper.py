from utils import polynomial_kernel,linear_kernel,plot_decision_boundary,rbf_kernel
from model import SVM,LinearRegression,knn,arbre_decision
import numpy as np
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
from sklearn.model_selection import train_test_split

def runSVM(data, features=("thalach", "oldpeak"), chemin_prefixe=None):

    # Preparation des donnees directement ici
    features = list(features)
    X = data[features].to_numpy(dtype=float)
    y = (2 * data["target"] - 1).to_numpy()        # cible 0/1 -> -1/+1 (format SVM)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.3, random_state=42
    )

    def chemin(nom):
        return f"{chemin_prefixe}_{nom}.png" if chemin_prefixe else None

    # lineaire
    svm_linear = SVM(kernel=linear_kernel, C=1.0)
    svm_linear.fit(X_train, y_train)
    accuracy = svm_linear.score(X_test, y_test)
    print(f"SVM lineaire     - accuracy test : {accuracy:.2f}")
    plot_decision_boundary(svm_linear, X_train, y_train, f'Accuracy: {accuracy:.2f}', 'Linear', chemin('linear'))

    # polynomiale
    svm_poly = SVM(kernel=lambda x, y: polynomial_kernel(x, y, degree=3), C=1.0)
    svm_poly.fit(X_train, y_train)
    accuracy = svm_poly.score(X_test, y_test)
    print(f"SVM polynomial   - accuracy test : {accuracy:.2f}")
    plot_decision_boundary(svm_poly, X_train, y_train, f'Accuracy: {accuracy:.2f}', 'Polynomial', chemin('poly'))

    # RBF
    svm_rbf = SVM(kernel=lambda x, y: rbf_kernel(x, y, gamma=0.5), C=1.0)
    svm_rbf.fit(X_train, y_train)
    accuracy = svm_rbf.score(X_test, y_test)
    print(f"SVM RBF          - accuracy test : {accuracy:.2f}")
    plot_decision_boundary(svm_rbf, X_train, y_train, f'Accuracy: {accuracy:.2f}', 'RBF', chemin('rbf'))

def runArbre(data):
    train, test = train_test_split(data, test_size=0.3, random_state=42)

    bons = 0
    for i in range(len(test)):
        if (arbre_decision(test.iloc[i]) == test.iloc[i]["target"]):
            bons += 1
    accuracy = bons / len(test)

    accuracy = bons / len(test)
    print(f"Précision finale : {accuracy:.2f}")

    ex = test.iloc[0]
    pred = arbre_decision(ex)

    # Schema de l'arbre
    plot_arbre()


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



def plot_arbre(chemin=None):
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.axis("off")

    def noeud(x, y, texte, couleur):
        ax.text(x, y, texte, ha="center", va="center", fontsize=9,
                bbox=dict(boxstyle="round,pad=0.4", facecolor=couleur, edgecolor="black"))

    def lien(x1, y1, x2, y2, label):
        ax.plot([x1, x2], [y1, y2], color="black", lw=1)
        ax.text((x1 + x2) / 2, (y1 + y2) / 2, label, fontsize=8, color="darkblue",
                ha="center", va="center",
                bbox=dict(boxstyle="round,pad=0.1", facecolor="white", edgecolor="none"))

    noeud(0.5, 0.92, "age >= 60", "#cfe8ff")
    noeud(0.24, 0.58, "thalach <= 150", "#cfe8ff")
    noeud(0.76, 0.58, "cp <= 2", "#cfe8ff")
    noeud(0.09, 0.18, "NORMAL (0)", "#00ff37")
    noeud(0.39, 0.18, "MALADE (1)", "#ff0000")
    noeud(0.63, 0.18, "NORMAL (0)", "#03fa38")
    noeud(0.93, 0.18, "MALADE (1)", "#ef0d0d")

    lien(0.5, 0.87, 0.24, 0.64, "oui")
    lien(0.5, 0.87, 0.76, 0.64, "non")
    lien(0.24, 0.52, 0.09, 0.24, "oui")
    lien(0.24, 0.52, 0.39, 0.24, "non")
    lien(0.76, 0.52, 0.63, 0.24, "oui")
    lien(0.76, 0.52, 0.93, 0.24, "non")

    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_title("Arbre de decision")
    fig.tight_layout()

    if chemin:
        fig.savefig(chemin, dpi=120, bbox_inches="tight")
    else:
        plt.show()