import numpy as np
import matplotlib.pyplot as plt

# Define kernel functions
def linear_kernel(x1, x2):
    return np.dot(x1, x2)

def polynomial_kernel(x1, x2, degree=3):
    return (np.dot(x1, x2) + 1) ** degree

def rbf_kernel(x1, x2, gamma=1.0):
    return np.exp(-gamma * np.linalg.norm(x1 - x2) ** 2)


# Create a meshgrid for visualization
def plot_decision_boundary(svm, X, y, title, kernel_name, chemin=None):
    # Grille fixe de 120x120 points (au lieu d'un pas h=0.02 qui en creait 130 000)
    n_grille = 120
    x_min, x_max = X[:, 0].min() - 1, X[:, 0].max() + 1
    y_min, y_max = X[:, 1].min() - 1, X[:, 1].max() + 1
    xx, yy = np.meshgrid(
        np.linspace(x_min, x_max, n_grille),
        np.linspace(y_min, y_max, n_grille),
    )

    # Prediction sur chaque point de la grille
    Z = svm.predict(np.c_[xx.ravel(), yy.ravel()])
    Z = Z.reshape(xx.shape)

    fig, ax = plt.subplots()
    ax.contourf(xx, yy, Z, alpha=0.8, cmap=plt.cm.RdYlBu)

    # Points d'entrainement
    scatter = ax.scatter(X[:, 0], X[:, 1], c=y, edgecolors="k", cmap=plt.cm.RdYlBu)

    # Vecteurs de support (cercles noirs)
    ax.scatter(svm.support_vectors[:, 0], svm.support_vectors[:, 1],
               s=100, linewidth=1, facecolors="none", edgecolors="k")

    ax.set_xlim(xx.min(), xx.max())
    ax.set_ylim(yy.min(), yy.max())
    ax.set_title(f"SVM - noyau {kernel_name}\n{title}")
    ax.set_xlabel("Variable 1")
    ax.set_ylabel("Variable 2")
    fig.colorbar(scatter)
    fig.tight_layout()

    if chemin:
        fig.savefig(chemin, dpi=120, bbox_inches="tight")
        print(f"Figure enregistree dans {chemin}")
    else:
        plt.show()


# ---------------------------------------------------------------------------
# Correlation de Pearson (implementation "maison", sans librairie dediee)
# ---------------------------------------------------------------------------
import math


def pearson(x, y):
    n = len(x)
    moy_x = sum(x) / n
    moy_y = sum(y) / n

    num = 0.0
    somme_x = 0.0
    somme_y = 0.0

    for i in range(n):
        dx = x[i] - moy_x
        dy = y[i] - moy_y
        num += dx * dy
        somme_x += dx * dx
        somme_y += dy * dy

    return num / math.sqrt(somme_x * somme_y)


def matrice_correlation(data):
    colonnes = list(data.columns)
    matrice = {}
    for c1 in colonnes:
        matrice[c1] = {}
        for c2 in colonnes:
            matrice[c1][c2] = pearson(list(data[c1]), list(data[c2]))
    return matrice


def afficher_matrice(matrice, chemin=None):
    colonnes = list(matrice.keys())
    n = len(colonnes)

    # Transformer le dictionnaire en tableau 2D de valeurs
    valeurs = [[matrice[c1][c2] for c2 in colonnes] for c1 in colonnes]

    fig, ax = plt.subplots(figsize=(9, 8))

    # Carte de chaleur : couleur divergente centree sur 0 (-1 rouge, +1 bleu)
    image = ax.imshow(valeurs, cmap="coolwarm", vmin=-1, vmax=1)

    # Graduations avec le nom des colonnes
    ax.set_xticks(range(n))
    ax.set_yticks(range(n))
    ax.set_xticklabels(colonnes, rotation=90)
    ax.set_yticklabels(colonnes)

    # Ecrire la valeur dans chaque case
    for i in range(n):
        for j in range(n):
            v = valeurs[i][j]
            couleur = "white" if abs(v) > 0.5 else "black"
            ax.text(j, i, f"{v:.2f}", ha="center", va="center",
                    color=couleur, fontsize=7)

    fig.colorbar(image, label="Coefficient de Pearson")
    ax.set_title("Matrice de correlation (Pearson)")
    fig.tight_layout()

    plt.show()


def boite_moustache(data, chemin=None):
    colonnes = list(data.columns)
    donnees = [list(data[c]) for c in colonnes]

    fig, ax = plt.subplots(figsize=(11, 6))
    ax.boxplot(donnees)

    # Nom des variables sous chaque boite
    ax.set_xticks(range(1, len(colonnes) + 1))
    ax.set_xticklabels(colonnes, rotation=90)

    ax.set_title("Boites a moustaches des variables (donnees normalisees)")
    ax.set_ylabel("Valeur")
    ax.grid(True, axis="y", linestyle="--", alpha=0.5)
    fig.tight_layout()

    if chemin:
        fig.savefig(chemin, dpi=120, bbox_inches="tight")
        print(f"Boxplot enregistre dans {chemin}")
    else:
        plt.show()

