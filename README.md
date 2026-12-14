# RC5.06 - Mini-Projet : Analyse du Heart Disease Dataset

## 1. Présentation du projet

**Thème :** Santé  
**Dataset :** Heart Disease Dataset  
**Problématique :** Peut-on prédire une maladie cardiaque à partir de données médicales d'un patient ?

Ce projet a pour objectif d'analyser un jeu de données médicales afin d'étudier les facteurs associés aux maladies cardiaques et de mettre en place des modèles de Machine Learning capables de prédire la présence d'une maladie cardiaque chez un patient.

L'analyse repose sur différentes techniques de traitement des données, de visualisation et d'apprentissage automatique.

## 2. Dataset

Le fichier `heart.csv` contient des données médicales concernant des patients. Chaque ligne représente un patient et chaque colonne correspond à une caractéristique médicale.

Le dataset comporte 14 variables :

| Variable | Description | Type / Valeurs |
|---|---|---|
| `age` | Âge du patient. | Entier (`int`) |
| `sex` | Sexe du patient. | Binaire (`0` ou `1`) |
| `cp` | Type de douleur à la poitrine (*chest pain*). | Catégorielle (`0`, `1`, `2` ou `3`) |
| `trestbps` | Tension artérielle au repos, en mmHg. | Entier (`int`) |
| `chol` | Taux de cholestérol, en mg/dL. | Entier (`int`) |
| `fbs` | Indique si la glycémie à jeun est supérieure à 120 mg/dL. | Binaire (`0` ou `1`) |
| `restecg` | Résultat de l'électrocardiogramme au repos. | Catégorielle (`0`, `1` ou `2`) |
| `thalach` | Fréquence cardiaque maximale atteinte lors d'un test d'effort, en battements par minute (bpm). | Entier (`int`) |
| `exang` | Indique si une angine de poitrine est provoquée par l'effort. | Binaire (`0` ou `1`) |
| `oldpeak` | Dépression du segment ST induite par l'effort, mesurée par rapport au repos. | Décimal (`float`) |
| `slope` | Pente du segment ST lors de l'effort. | Catégorielle (`0`, `1` ou `2`) |
| `ca` | Nombre de grands vaisseaux sanguins visualisés par fluoroscopie. | Entier (`0`, `1`, `2` ou `3`) |
| `thal` | Résultat du test de thalassémie, renseignant notamment sur l'irrigation sanguine du muscle cardiaque. | Catégorielle (`1`, `2` ou `3`) |
| `target` | Variable cible indiquant la présence ou l'absence d'une maladie cardiaque. | Binaire (`0` ou `1`) |

### Variable cible : `target`

La variable `target` est celle que les modèles de Machine Learning cherchent à prédire.

- `0` : absence de maladie cardiaque.
- `1` : présence d'une maladie cardiaque.

Elle permet donc de réaliser un problème de **classification binaire supervisée** à partir des caractéristiques médicales des patients.

###

## 3. Structure du projet

```text
.
├── data/
│   └── heart.csv
├── README.md
├── requirements.txt
└── src/
    ├── main.ipynb
    ├── main.py
    ├── model.py
    ├── model_wapper.py
    └── utils.py
```

### Description des fichiers

- **data/heart.csv** : jeu de données utilisé pour l'analyse.
- **src/main.ipynb** : notebook Jupyter permettant d'explorer les données et de visualiser les résultats.
- **src/main.py** : point d'entrée principal du programme.
- **src/model.py** : définition et configuration des modèles de Machine Learning.
- **src/model_wapper.py** : gestion de l'exécution des modèles.
- **src/utils.py** : fonctions utilitaires utilisées dans le projet.

## 4. Prérequis

Pour exécuter le projet, il faut disposer de :

- Python 3.12 ou supérieur.
- pip (gestionnaire de paquets Python).
- Git (facultatif, pour récupérer le projet).

## 5. Installation

### 5.1. Récupérer le projet

```bash
git clone <URL_DU_DEPOT>
cd RC5.06-Mini-Projet-Analyse_heart_disease_dataset
```

### 5.2. Créer un environnement virtuel

**Sous Linux :**

```bash
python3 -m venv .venv
source .venv/bin/activate
```

**Sous Windows :**

```bash
python -m venv .venv
.venv\Scripts\activate
```

### 5.3. Installer les dépendances

Installer les bibliothèques nécessaires :

```bash
pip install -r requirements.txt
```