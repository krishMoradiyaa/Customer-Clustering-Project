
from pathlib import Path

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

from scipy.cluster.hierarchy import dendrogram, linkage
from sklearn.cluster import AgglomerativeClustering, DBSCAN, KMeans
from sklearn.decomposition import PCA
from sklearn.impute import SimpleImputer
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler


# --------------------------------------------------
# 1. PROJECT PATHS AND SETTINGS
# --------------------------------------------------

ROOT_DIR = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT_DIR / "data" / "customers.csv"

OUTPUT_DIR = ROOT_DIR / "outputs"
RESULTS_DIR = OUTPUT_DIR / "results"
VISUALIZATIONS_DIR = OUTPUT_DIR / "visualizations"

FEATURES = ["Age", "Annual_Income", "Spending_Score"]
RANDOM_STATE = 42


# --------------------------------------------------
# 2. LOAD CUSTOMER DATA
# --------------------------------------------------

def load_customer_data(data_path=DATA_PATH):

    customers = pd.read_csv(data_path)

    missing_columns = [
        column for column in FEATURES
        if column not in customers.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Missing required columns: {', '.join(missing_columns)}"
        )

    return customers


# --------------------------------------------------
# 3. DATA PREPROCESSING
# --------------------------------------------------

def prepare_features(customers):

    imputer = SimpleImputer(strategy="median")
    scaler = StandardScaler()

    imputed_features = imputer.fit_transform(
        customers[FEATURES]
    )

    scaled_features = scaler.fit_transform(
        imputed_features
    )

    return scaled_features


# --------------------------------------------------
# 4. SAFE SILHOUETTE SCORE
# --------------------------------------------------

def safe_silhouette_score(features, labels):

    unique_labels = set(labels)

    if len(unique_labels) < 2:
        return None

    if unique_labels == {-1}:
        return None

    if -1 in unique_labels:
        non_noise = labels != -1
        features = features[non_noise]
        labels = labels[non_noise]

    if len(set(labels)) < 2 or len(labels) <= len(set(labels)):
        return None

    return silhouette_score(features, labels)


# --------------------------------------------------
# 5. ELBOW METHOD
# --------------------------------------------------

def create_elbow_plot(features):

    inertias = []
    cluster_range = range(1, 11)

    for k in cluster_range:

        model = KMeans(
            n_clusters=k,
            random_state=RANDOM_STATE,
            n_init=10
        )

        model.fit(features)
        inertias.append(model.inertia_)

    plt.figure(figsize=(8, 5))

    plt.plot(
        list(cluster_range),
        inertias,
        marker="o"
    )

    plt.title("Elbow Method for Optimal Clusters")
    plt.xlabel("Number of Clusters")
    plt.ylabel("Inertia")
    plt.xticks(list(cluster_range))
    plt.grid(alpha=0.3)

    plt.tight_layout()

    plt.savefig(
        VISUALIZATIONS_DIR / "elbow_plot.png",
        dpi=300
    )

    plt.close()


# --------------------------------------------------
# 6. HIERARCHICAL DENDROGRAM
# --------------------------------------------------

def create_dendrogram(features):

    linked = linkage(features, method="ward")

    plt.figure(figsize=(12, 6))

    dendrogram(
        linked,
        truncate_mode="lastp",
        p=30,
        leaf_rotation=90,
        leaf_font_size=9
    )

    plt.title("Hierarchical Clustering Dendrogram")
    plt.xlabel("Customer Groups")
    plt.ylabel("Euclidean Distance")

    plt.tight_layout()

    plt.savefig(
        VISUALIZATIONS_DIR / "dendrogram.png",
        dpi=300
    )

    plt.close()


# --------------------------------------------------
# 7. CUSTOMER CLUSTER VISUALIZATIONS
# --------------------------------------------------

def create_cluster_visualizations(customers, features):

    pca = PCA(n_components=2)
    reduced_features = pca.fit_transform(features)

    plot_data = pd.DataFrame({
        "Component 1": reduced_features[:, 0],
        "Component 2": reduced_features[:, 1],
        "KMeans": customers["KMeans_Cluster"],
        "Agglomerative": customers["Agglomerative_Cluster"],
        "DBSCAN": customers["DBSCAN_Cluster"]
    })

    fig, axes = plt.subplots(1, 3, figsize=(18, 5))

    algorithms = [
        ("KMeans", "K-Means Clustering"),
        ("Agglomerative", "Agglomerative Clustering"),
        ("DBSCAN", "DBSCAN Clustering")
    ]

    for ax, (column, title) in zip(axes, algorithms):

        sns.scatterplot(
            data=plot_data,
            x="Component 1",
            y="Component 2",
            hue=column,
            palette="tab10",
            s=55,
            ax=ax,
            legend=False
        )

        ax.set_title(title)

    plt.suptitle(
        "Customer Cluster Comparison using PCA",
        fontsize=15
    )

    plt.tight_layout()

    plt.savefig(
        VISUALIZATIONS_DIR / "cluster_comparison.png",
        dpi=300
    )

    plt.close()


# --------------------------------------------------
# 8. RUN CLUSTERING ALGORITHMS
# --------------------------------------------------

def run_clustering():

    customers = load_customer_data()
    scaled_features = prepare_features(customers)

    models = {
        "KMeans": KMeans(
            n_clusters=5,
            random_state=RANDOM_STATE,
            n_init=10
        ),

        "Agglomerative": AgglomerativeClustering(
            n_clusters=5
        ),

        "DBSCAN": DBSCAN(
            eps=0.5,
            min_samples=5
        )
    }

    scores = {}

    for name, model in models.items():

        labels = model.fit_predict(scaled_features)

        customers[f"{name}_Cluster"] = labels

        scores[name] = safe_silhouette_score(
            scaled_features,
            labels
        )

    return customers, scaled_features, scores


# --------------------------------------------------
# 9. SAVE RESULTS AND VISUALIZATIONS
# --------------------------------------------------

def main():

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    VISUALIZATIONS_DIR.mkdir(parents=True, exist_ok=True)

    customers, features, scores = run_clustering()

    # Save customer cluster assignments
    customer_output = RESULTS_DIR / "customer_segments.csv"

    customers.to_csv(
        customer_output,
        index=False
    )

    # Also save a copy in outputs for convenience
    customers.to_csv(
        OUTPUT_DIR / "customer_segments.csv",
        index=False
    )

    # Save model evaluation metrics
    metrics = pd.DataFrame([
        {
            "Algorithm": name,
            "Silhouette_Score": score
        }
        for name, score in scores.items()
    ])

    metrics.to_csv(
        RESULTS_DIR / "clustering_metrics.csv",
        index=False
    )

    # Generate visualizations
    create_elbow_plot(features)
    create_dendrogram(features)
    create_cluster_visualizations(customers, features)

    # Display evaluation results
    print("\nCUSTOMER CLUSTERING RESULTS")
    print("-" * 40)

    for name, score in scores.items():

        value = (
            "Not available"
            if score is None
            else f"{score:.3f}"
        )

        print(f"{name}: {value}")

    print("\nGenerated files:")

    print(customer_output)
    print(RESULTS_DIR / "clustering_metrics.csv")
    print(VISUALIZATIONS_DIR / "elbow_plot.png")
    print(VISUALIZATIONS_DIR / "dendrogram.png")
    print(VISUALIZATIONS_DIR / "cluster_comparison.png")

    print("\nProject execution completed successfully!")


if __name__ == "__main__":
    main()
