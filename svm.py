import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.datasets import load_iris, fetch_california_housing
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import cvxopt
import seaborn as sns
from matplotlib.cm import ScalarMappable
from sklearn.metrics import mean_squared_error, r2_score

sns.set_theme(style="whitegrid")
colors = sns.color_palette("viridis", 3)
plt.rcParams['figure.figsize'] = [10, 6]

data = pd.read_csv("data/heart.csv")
data = np.asarray(data)

#using the second and fourth features for visualization
X = data[:, [0, 4]]  # Assuming the second and fourth columns are features
y = data[:, -1]  # Assuming the last column is the target


X = X[y != 2]
y = y[y != 2]
y = 2 * y - 1  # Convert to -1 and 1 for SVM

# Split the data
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)

# Standardize the features
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# Define kernel functions
def linear_kernel(x1, x2):
    return np.dot(x1, x2)

def polynomial_kernel(x1, x2, degree=3):
    return (np.dot(x1, x2) + 1) ** degree

def rbf_kernel(x1, x2, gamma=1.0):
    return np.exp(-gamma * np.linalg.norm(x1 - x2) ** 2)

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

# Create a meshgrid for visualization
def plot_decision_boundary(svm, X, y, title, kernel_name):
    h = 0.02  # Step size in the mesh
    x_min, x_max = X[:, 0].min() - 1, X[:, 0].max() + 1
    y_min, y_max = X[:, 1].min() - 1, X[:, 1].max() + 1
    xx, yy = np.meshgrid(np.arange(x_min, x_max, h), np.arange(y_min, y_max, h))
    
    # Make predictions on the meshgrid
    Z = svm.predict(np.c_[xx.ravel(), yy.ravel()])
    Z = Z.reshape(xx.shape)
    
    # Create a color plot with decision boundary
    plt.figure()
    plt.contourf(xx, yy, Z, alpha=0.8, cmap=plt.cm.RdYlBu)
    
    # Plot the training points
    scatter = plt.scatter(X[:, 0], X[:, 1], c=y, edgecolors='k', cmap=plt.cm.RdYlBu)
    
    # Highlight support vectors
    plt.scatter(svm.support_vectors[:, 0], svm.support_vectors[:, 1], 
                s=100, linewidth=1, facecolors='none', edgecolors='k')
    
    plt.xlim(xx.min(), xx.max())
    plt.ylim(yy.min(), yy.max())
    plt.title(f'SVM with {kernel_name} Kernel\n{title}')
    plt.xlabel('Sepal length (standardized)')
    plt.ylabel('Sepal width (standardized)')
    plt.colorbar(scatter)
    plt.tight_layout()
    plt.show()


def run_svm():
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

if __name__ == "__main__":
    run_svm()