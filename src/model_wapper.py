from model import LinearRegression,arbre_decision,stats_descripitves
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split

def runArbre(data):
    train, test = train_test_split(data, test_size=0.3, random_state=42)

    bons = sum(arbre_decision(test.iloc[i]) == test.iloc[i]["target"] for i in range(len(test)))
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

    noeud(0.5, 0.92, "oldpeak <= 1", "#cfe8ff")
    noeud(0.24, 0.58, "thalach > 150", "#cfe8ff")
    noeud(0.76, 0.58, "exang == 1", "#cfe8ff")
    noeud(0.09, 0.18, "MALADE (1)", "#ff0000")
    noeud(0.39, 0.18, "SAIN (0)", "#00ff37")
    noeud(0.63, 0.18, "SAIN (0)", "#03fa38")
    noeud(0.93, 0.18, "MALADE (1)", "#ef0d0d")

    lien(0.5, 0.87, 0.24, 0.64, "oui")
    lien(0.5, 0.87, 0.76, 0.64, "non")
    lien(0.24, 0.52, 0.09, 0.24, "oui")
    lien(0.24, 0.52, 0.39, 0.24, "non")
    lien(0.76, 0.52, 0.63, 0.24, "oui")
    lien(0.76, 0.52, 0.93, 0.24, "non")

    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_title("Arbre de decision (non-automatise)")
    fig.tight_layout()

    if chemin:
        fig.savefig(chemin, dpi=120, bbox_inches="tight")
    else:
        plt.show()

def runStatsDesc(data,columns=["mean","std","min","25%","50%","75%","max"]):
    print("Stats malades:")
    print(stats_descripitves(data.loc[data["target"] == 1]).T[columns])
    print("Stats non malades:")
    print(stats_descripitves(data.loc[data["target"] == 0]).T[columns])