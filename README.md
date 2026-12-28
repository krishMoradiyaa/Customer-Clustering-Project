# Customer Clustering Project

## Overview

This project focuses on customer segmentation using unsupervised machine learning techniques. The objective is to identify groups of customers with similar characteristics based on their age, annual income, and spending score.

By applying different clustering algorithms, the project explores customer behaviour, identifies distinct customer segments, and demonstrates how machine learning can support data-driven business decisions.

## Project Objectives

- Explore and understand customer data.
- Perform data cleaning and preprocessing.
- Apply multiple unsupervised machine learning algorithms.
- Identify meaningful customer segments.
- Evaluate and compare clustering performance.
- Visualize clustering results and understand customer groups.

## Dataset

The dataset contains customer information, including:

- Customer ID
- Gender
- Age
- Annual Income
- Spending Score

For clustering, the following numerical features are used:

- Age
- Annual Income
- Spending Score

## Machine Learning Algorithms

The project implements and compares three clustering algorithms:

- **K-Means Clustering:** Groups customers into five clusters based on feature similarity.
- **Agglomerative Clustering:** Uses a hierarchical approach to identify customer groups.
- **DBSCAN:** Identifies clusters based on data density and detects potential noise points.

## Technologies & Libraries

- Python
- Pandas
- NumPy
- Scikit-learn
- Matplotlib
- Seaborn
- SciPy
- Jupyter Notebook

## Project Structure

```text
Customer-Clustering-Project/
│
├── data/
│   └── customers.csv
│
├── notebooks/
│   └── clustering_project_aatman.ipynb
│
├── src/
│   └── cluster_customers.py
│
├── outputs/
│   ├── results/
│   │   ├── customer_segments.csv
│   │   └── clustering_metrics.csv
│   │
│   ├── visualizations/
│   │   ├── cluster_comparison.png
│   │   ├── dendrogram.png
│   │   └── elbow_plot.png
│   │
│   └── customer_segments.csv
│
├── requirements.txt
├── .gitignore
└── README.md
```

## Project Workflow

1. Load and explore the customer dataset.
2. Handle missing values using median imputation.
3. Standardize numerical features using StandardScaler.
4. Apply K-Means, Agglomerative Clustering, and DBSCAN.
5. Evaluate clustering performance using Silhouette Scores.
6. Generate clustering visualizations.
7. Export customer segmentation results and evaluation metrics.

## Evaluation Metrics & Analysis

The project uses the following evaluation and analysis techniques:

- **Silhouette Score:** Measures how well-separated the identified clusters are.
- **Elbow Method:** Helps analyze the appropriate number of clusters for K-Means.
- **Dendrogram:** Visualizes hierarchical relationships between data points.
- **Cluster Comparison:** Compares the results produced by different clustering algorithms.

## Results & Visualizations

The project generates the following outputs:

- Elbow Method plot.
- Hierarchical clustering dendrogram.
- Cluster comparison visualization.
- Customer segmentation results in CSV format.
- Clustering performance metrics in CSV format.

All generated results are stored in the `outputs/` directory.

## Installation & Execution

### 1. Clone the repository

```bash
git clone https://github.com/krishMoradiyaa/Customer-Clustering-Project.git
```

### 2. Navigate to the project directory

```bash
cd Customer-Clustering-Project
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Run the clustering script

```bash
python src/cluster_customers.py
```

The script generates customer segmentation results, evaluation metrics, and visualizations in the `outputs/` directory.

## Expected Business Applications

- Customer segmentation.
- Targeted marketing strategies.
- Customer behaviour analysis.
- Identification of high-value customer groups.
- Data-driven business decision-making.

## Project Status

**Completed:** The project implements three clustering algorithms, evaluates their performance, and generates customer segmentation results and visualizations.

## Author

**Krish Moradiya**

Applied Artificial Intelligence Student  
Technische Hochschule Rosenheim
