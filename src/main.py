import pandas as pd
from sklearn.preprocessing import MinMaxScaler
from model_wapper import runLR,runKNN, runSVM, runPCA, runArbre
from utils import matrice_correlation, afficher_matrice, boite_moustache

# Extract
try:
    data = pd.read_csv("data/heart.csv",sep=",")
    data = data.drop_duplicates()
    print("Data load success")
except:
    print("Error on Data load")

# Transform

# Remove spaces from column names
data.columns = data.columns.str.strip()

data_non_normalise = data.copy()

# get columns name
columns = data.columns

afficher_matrice(matrice_correlation(data))
print()

#Normaliser les données avec min-max
scaler = MinMaxScaler()
data = scaler.fit_transform(data)

# Load
data = pd.DataFrame(data,columns=columns)

boite_moustache(data)

#separation des données
data_train = data.sample(frac=0.7, random_state=42)
data_test = data.drop(index=data_train.index)


# Sort by age
data = data.sort_values("age")

# Select features and target
X = data["age"].values
y = data["thalach"].values

# runLR(X,y)

while True:
    choice = input(
        "Choose a model to run\nLR : 1\nKNN : 2\nPCA : 3\nSVM : 4\nArbre : 5\nor type '0' to quit: "
    ).strip().upper()

    if choice == "1":
        runLR(X, y)
    elif choice == "2":
        runKNN(data_train, data_test)
    elif choice == "3":
        runPCA(data)
    elif choice == "4":
        runSVM(data)
    elif choice == "5":
        runArbre(data_non_normalise)
    elif choice == "0":
        break
    else:
        print("Invalid choice. Please try again.")

