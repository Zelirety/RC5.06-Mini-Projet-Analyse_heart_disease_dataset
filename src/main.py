import pandas as pd
from sklearn.preprocessing import MinMaxScaler
from model_wapper import runStatsDesc, runArbre, runLR
from utils import matrice_correlation, afficher_matrice, boite_moustache
from model import arbre_decision


# Extract
try:
    data = pd.read_csv("data/heart.csv", sep=",")
    print("Data load success")
except:
    print("Error on Data load")

# Transform

# Remove spaces from column names
data.columns = data.columns.str.strip()
# get columns name
columns = data.columns
# retirer les doublons
data = data.drop_duplicates()

# Copie des donnees brutes (pour l'arbre et les stats : vraies unites)
data_non_norm = data.copy()

# Normaliser les donnees avec min-max
scaler = MinMaxScaler()
data = scaler.fit_transform(data)
data = pd.DataFrame(data, columns=columns)

# separation des donnees
data_train = data.sample(frac=0.7, random_state=42)
data_test = data.drop(index=data_train.index)

# Sort by age
data = data.sort_values("age")

# Variables pour la regression lineaire (age -> thalach)
X = data["age"].values
y = data["thalach"].values


# Menu interactif : choisir quoi executer
while True:
    choix = input(
        "\nQue veux-tu executer ?\n"
        "1 : Matrice de correlation\n"
        "2 : Boites a moustaches\n"
        "3 : Statistiques descriptives\n"
        "4 : Regression lineaire\n"
        "5 : Arbre de decision\n"
        "6 : Tester un patient (demo oral)\n"
        "0 : Quitter\n"
    ).strip()

    if choix == "1":
        afficher_matrice(matrice_correlation(data_non_norm))
    elif choix == "2":
        boite_moustache(data)
    elif choix == "3":
        runStatsDesc(data_non_norm)
    elif choix == "4":
        runLR(X, y)
    elif choix == "5":
        runArbre(data_non_norm)
    elif choix == "6":
        patient = {
            "age": 55, "sex": 1, "cp": 2, "trestbps": 130,
            "chol": 240, "thalach": 150, "exang": 0, "oldpeak": 1.2,
        }
        resultat = arbre_decision(patient)
        print("Resultat pour le patient test :", "MALADE (1)" if resultat == 1 else "SAIN (0)")
    elif choix == "0":
        break
    else:
        print("Choix invalide")
