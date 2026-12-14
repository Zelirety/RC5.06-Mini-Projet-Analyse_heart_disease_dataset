import pandas as pd
from sklearn.preprocessing import MinMaxScaler
from sklearn.decomposition import PCA
import matplotlib.pyplot as plt
from model import knn

#importer csv 
try:
    data = pd.read_csv("../data/heart.csv",sep=",")
    print("Data load success")
except:
    print("Error on Data load")


#Normaliser les données avec min-max
scaler = MinMaxScaler()
data = scaler.fit_transform(data)
data = pd.DataFrame(data)

#analyse de la precision en fonction de k
data_train = data.sample(frac=0.5, random_state=42)
data_test = data.drop(index=data_train.index)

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