import numpy as np
import matplotlib.pyplot as plt
from utils import *
from base_functions import *


X = load_data()
K = 3
max_iters = 10

# Set initial centroids by picking random examples from the dataset
initial_centroids = kMeans_init_centroids(X, K)
print(f"Initial Random Centroids are : {initial_centroids}")

# Run K-Means
centroids, idx = run_kMeans(X, initial_centroids, max_iters, plot_progress=True)