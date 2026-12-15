import numpy as np
import cvxopt  
from utils import linear_kernel


#fonction knn
def knn(data,labels,vect,nb_neighbors=5):
    dists = np.linalg.norm(data-vect,axis=1)

    label_found , nb_per_label= np.unique(labels.iloc[np.argsort(dists)][:nb_neighbors],return_counts=True)
    return label_found[np.argmax(nb_per_label)]
    ...

class LinearRegression:
    def __init__(self):
        self.m = None
        self.b = None

    def fit(self, X_train, y_train):
        X_train = np.array(X_train).flatten()
        y_train = np.array(y_train)

        x_mean = X_train.mean()
        y_mean = y_train.mean()

        num = 0
        den = 0

        for i in range(len(X_train)):
            num += (X_train[i] - x_mean) * (y_train[i] - y_mean)
            den += (X_train[i] - x_mean) ** 2

        self.m = num / den
        self.b = y_mean - (self.m * x_mean)

        print("Slope (m):", self.m)
        print("Intercept (b):", self.b)

    def predict(self, X_test):
        X_test = np.array(X_test).flatten()
        return self.m * X_test + self.b

    def score(self, X_test, y_test):
        y_test = np.array(y_test)
        y_prediction = self.predict(X_test)

        ss_res = np.sum((y_test - y_prediction) ** 2)
        ss_tot = np.sum((y_test - y_test.mean()) ** 2)

        return 1 - (ss_res / ss_tot)



class SVM:
    def __init__(self, kernel=linear_kernel, C=1.0):
        self.kernel = kernel
        self.C = C  # Regularization parameter
        self.alphas = None
        self.support_vectors = None
        self.support_vector_labels = None
        self.b = 0  # Bias term
    
    def fit(self, X, y):
        n_samples, n_features = X.shape
        
        # Compute the Gram matrix (kernel matrix)
        K = np.zeros((n_samples, n_samples))
        for i in range(n_samples):
            for j in range(n_samples):
                K[i, j] = self.kernel(X[i], X[j])
        
        # Set up the quadratic programming problem for CVXOPT
        P = cvxopt.matrix(np.outer(y, y) * K)
        q = cvxopt.matrix(-np.ones(n_samples))
        
        # Inequality constraints: 0 <= alpha <= C
        G = cvxopt.matrix(np.vstack((-np.eye(n_samples), np.eye(n_samples))))
        h = cvxopt.matrix(np.hstack((np.zeros(n_samples), np.ones(n_samples) * self.C)))
        
        # Equality constraint: sum(alpha_i * y_i) = 0
        A = cvxopt.matrix(y.astype(float).reshape(1, -1))
        b = cvxopt.matrix(0.0)
        
        # Solve the QP problem
        cvxopt.solvers.options['show_progress'] = False
        solution = cvxopt.solvers.qp(P, q, G, h, A, b)
        
        # Extract the Lagrange multipliers
        alphas = np.array(solution['x']).reshape(-1)
        
        # Find support vectors (alphas > 1e-5)
        sv_indices = alphas > 1e-5
        self.alphas = alphas[sv_indices]
        self.support_vectors = X[sv_indices]
        self.support_vector_labels = y[sv_indices]
        
        # Compute the bias term
        self.b = 0
        for i in range(len(self.alphas)):
            self.b += self.support_vector_labels[i]
            self.b -= np.sum(self.alphas * self.support_vector_labels * 
                            [self.kernel(self.support_vectors[i], x) for x in self.support_vectors])
        self.b /= len(self.alphas)
    
    def predict(self, X):
        y_pred = np.zeros(len(X))
        for i, x in enumerate(X):
            s = 0
            for alpha, sv, sv_y in zip(self.alphas, self.support_vectors, self.support_vector_labels):
                s += alpha * sv_y * self.kernel(x, sv)
            y_pred[i] = s + self.b
        return np.sign(y_pred)
    
    def score(self, X, y):
        y_pred = self.predict(X)
        return np.mean(y_pred == y)

def arbre_decision(data):
    if data["age"] >= 60:
        if data["thalach"] <= 150:
            return 0
        else:
            return 1
    else:
        if data["cp"] == 0:
            return 0
        else:
            return 1
