import numpy as np
from sklearn.neighbors import NearestNeighbors

def compute_laplacian_matrix(adj_matrix):
    degree_matrix = np.diag(np.sum(adj_matrix, axis=1))
    laplacian_matrix = degree_matrix - adj_matrix
    return laplacian_matrix


def gaussian_kernel(distances, sigma=1.0):

    return np.exp(-distances / (2*sigma**2))

def distance_oshi(x):
    x_norm_squared = np.sum(x ** 2, axis=1)

    y_norm_squared = np.sum(x ** 2, axis=1)

    distances_squared = -2 * x.dot(x.T) + x_norm_squared[:, np.newaxis] + y_norm_squared[np.newaxis, :]

    distances = distances_squared
    return distances

def compute_knn_gaussian_adjacency_matrix(data, k, sigma=100.0):

    distances = distance_oshi(data)

    gaussian_similarities = gaussian_kernel(distances - np.diag(distances), sigma)

    nbrs = NearestNeighbors(n_neighbors=k + 1, algorithm='auto').fit(data)
    _, indices = nbrs.kneighbors(data)

    n_samples = data.shape[0]
    adjacency_matrix = np.zeros((n_samples, n_samples))

    for i in range(n_samples):
        for j in indices[i]:
            if i != j: 
                adjacency_matrix[i, j] = gaussian_similarities[i, j]

    return adjacency_matrix