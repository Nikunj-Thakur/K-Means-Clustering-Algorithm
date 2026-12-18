# 🧭 K-Means: Watch Clusters Take Shape

> A visual, from-scratch walkthrough of the K-means clustering algorithm — from choosing starting points to watching centroids move.

This project groups a two-dimensional dataset into **three clusters**. You can compare two ways to start the algorithm: manually chosen centroids and centroids sampled from the data. The plots show how each starting choice affects the path K-means takes.

The included dataset contains **300 points with two features** each, so every example can be drawn on a 2D chart.

## What you'll learn

- How K-means assigns examples to their nearest centroid.
- Why each cluster center is recalculated as the mean of its assigned points.
- How initialization affects convergence and the final clustering.
- Why K-means can settle at a local optimum instead of the globally best grouping.

## K-means in a nutshell

Each row of the dataset is a point `x_i`. For a chosen number of clusters `K`, K-means repeats two steps:

1. **Assign:** give each point the label of its nearest centroid.
2. **Update:** move each centroid to the mean of the points assigned to it.

```mermaid
flowchart LR
    A[Choose K initial centroids] --> B[Assign each point<br/>to its nearest centroid]
    B --> C[Recompute each centroid<br/>as its cluster mean]
    C -->|repeat| B
    C --> D[Return centroids and<br/>point assignments]
```

The algorithm tries to reduce the **within-cluster sum of squared distances**:

```text
J = Σᵢ ||xᵢ − c(labelᵢ)||²
```

where `c(labelᵢ)` is the centroid of the cluster assigned to point `xᵢ`.

## Initialization changes the journey

The saved plots illustrate the centroid paths and assignments. Points are colored by their assigned cluster; the black `×` markers and connecting lines show centroid locations and movement.

| Experiment | What to notice |
|---|---|
| **Hand-picked starting points** | ![K-means with static, hand-picked initial centroids](images/Static_Initialization.png) |
| **Random starting points** | ![K-means with randomly sampled initial centroids](images/Random_Initialization.png) |
| **A less favorable random start** | ![A random initialization that converges to a local minimum](images/Random_Initialization_Local_Minima.png) |

K-means is sensitive to its starting centroids. A poor start can lead to an inferior local solution, so it is common to run the algorithm several times with different initializations and keep the result with the lowest objective value.

## Next step: K-means++ initialization

The current random-initialization script chooses `K` data points uniformly at random (without replacement). It can accidentally choose several points from one region and leave another region without a nearby starting centroid.

**K-means++ changes only how the starting centroids are selected.** After seeding, it runs the same nearest-centroid assignment and mean-update steps as ordinary K-means:

1. Choose the first centroid uniformly from the dataset.
2. For every data point `x`, calculate `D(x)`, its distance to the nearest centroid already chosen.
3. Choose the next centroid from the data with probability proportional to `D(x)²`:

   ```text
   P(x is selected) = D(x)² / Σᵧ D(y)²
   ```

4. Repeat the distance-weighted selection until there are `K` centroids, then run ordinary K-means.

Because points far from existing centroids have a higher chance of being selected, K-means++ tends to spread the initial centers across the data. This often leads to a better starting objective and can reduce the number of Lloyd iterations, but it costs extra distance calculations and **does not guarantee** the globally optimal clustering.

| Initialization | How starting centers are chosen | Main trade-off |
|---|---|---|
| Current random method | Uniformly sample `K` distinct rows | Simple and quick, but seeds may be poorly spread |
| K-means++ | First seed is uniform; each later seed is sampled with probability proportional to its squared distance from the nearest chosen seed | Usually better-spread seeds and often a better result, with additional initialization work |

Implementing this distance-weighted seeding as a separate initializer would be a useful next step for this project. The existing `kMeans_init_centroids` function is the uniform-random method, not K-means++.

## Project structure

```text
K-Means/
├── k_means_static_init_algo.py       # Run with manually selected initial centroids
├── k_means_random_init_algo.py        # Run with randomly sampled initial centroids
├── base_functions.py                 # K-means algorithm and core operations
├── utils.py                          # Dataset loader and plotting helpers
├── README.md                         # Project guide and algorithm walkthrough
├── data/
│   └── ex7_X.npy                     # 300 × 2 example dataset
└── images/
    ├── Static_Initialization.png
    ├── Random_Initialization.png
    └── Random_Initialization_Local_Minima.png
```

### What each file does

- **`k_means_static_init_algo.py`** — Loads the dataset, prints a few examples, uses three manually selected starting centroids (`[3, 3]`, `[6, 2]`, `[8, 5]`), then runs K-means for 15 iterations with progress plotting.
- **`k_means_random_init_algo.py`** — Loads the same dataset, sets `K = 3`, picks starting points using `kMeans_init_centroids`, and runs 10 plotted iterations. This is **plain random-example initialization**, not K-means++ distance-weighted seeding.
- **`base_functions.py`** — Contains the algorithm:
  - `find_closest_centroids(X, centroids)` returns the closest-centroid index for each row in `X`.
  - `compute_centroids(X, idx, K)` calculates the mean point for each cluster.
  - `run_kMeans(...)` repeats assignment and update steps, optionally plotting progress.
  - `kMeans_init_centroids(X, K)` selects `K` data points after randomly shuffling the rows.
- **`utils.py`** — Loads the `.npy` dataset and provides plotting helpers for the 2D points, centroid paths, and optional color/RGB visualizations.
- **`data/ex7_X.npy`** — NumPy array of shape `(300, 2)` containing the points being clustered.
- **`images/`** — Saved plots used above to compare initialization behavior.

## Run it

Install the required third-party packages:

```powershell
python -m pip install numpy matplotlib
```

Run either example **from the directory containing the `K-Means` folder** (the repository root in this workspace). The dataset loader uses a path relative to that working directory.

```powershell
python .\K-Means\k_means_static_init_algo.py
```

Or try the randomly initialized version:

```powershell
python .\K-Means\k_means_random_init_algo.py
```

The scripts print iteration progress and display a Matplotlib figure. Close the figure window to finish the run.

## Things to experiment with

- Change `K` to see how the number of clusters changes the partition.
- Try different initial centroids in `k_means_static_init_algo.py`.
- Run the random-initialization example repeatedly and compare the resulting plots.
- Change `max_iters` to inspect how far the centroids move in each run.

## Implementation notes

- This implementation runs for a fixed number of iterations; it does not stop early when centroids stop moving.
- Random initialization is not seeded, so results can vary between runs.
- Empty clusters are not specially handled in `compute_centroids`; a cluster with no assigned points can produce invalid centroid values.
- The random-initialization script is a useful comparison; it does not implement K-means++ seeding.
