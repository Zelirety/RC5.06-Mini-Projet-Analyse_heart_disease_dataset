import pandas as pd
from sklearn.preprocessing import MinMaxScaler
from model_wapper import runLR,runKNN

# Extract
try:
    data = pd.read_csv("data/heart.csv",sep=",")
    print("Data load success")
except:
    print("Error on Data load")

# Transform

# Remove spaces from column names
data.columns = data.columns.str.strip()    
# get columns name
columns = data.columns

#Normaliser les données avec min-max
scaler = MinMaxScaler()
data = scaler.fit_transform(data)

# Load
data = pd.DataFrame(data,columns=columns)

#separation des données
data_train = data.sample(frac=0.7, random_state=42)
data_test = data.drop(index=data_train.index)


# Sort by age
data = data.sort_values("age")

# Select features and target
X = data["age"].values
y = data["thalach"].values

# runLR(X,y)

runKNN(data_train,data_test)
