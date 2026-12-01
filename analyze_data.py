import csv
import os

import matplotlib
# save figures without opening interactive windows
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
from scipy import stats

graph_types = ["ER1", "ER4", "SF1", "SF4"]
node_counts = [25, 50]
sample_sizes = [500, 1000, 2000]
noise_distributions = ["gaussian", "laplace", "uniform"]
colors = ["#2878B5", "#E07A24", "#369C78", "#9467BD"]
graph_metrics = []
dataset_metrics = []
graphs = {}

# create the results directory if it does not already exist
os.makedirs("results", exist_ok=True)
plt.rcParams.update({"font.size": 10, "axes.spines.top": False,
                     "axes.spines.right": False, "figure.dpi": 120})

for graph_type in graph_types:
    for nodes in node_counts:
        dag = np.load(f"datasets/dag_{graph_type}_{nodes}.npy")
        assert dag.shape == (nodes, nodes)
        assert ((dag == 0) | (dag == 1)).all()
        # convert adjacency entries into directed edges, including isolated nodes
        graph = nx.from_numpy_array(dag, create_using=nx.DiGraph)
        assert nx.is_directed_acyclic_graph(graph)
        graphs[(graph_type, nodes)] = graph
        in_degree = dag.sum(axis=0)
        out_degree = dag.sum(axis=1)
        roots = in_degree == 0
        graph_metrics.append({
            "graph_type": graph_type,
            "node_count": nodes,
            "edge_count": graph.number_of_edges(),
            # directed density uses nodes * (nodes - 1) possible directed edges
            "graph_density": nx.density(graph),
            "average_in_degree": float(in_degree.mean()),
            "average_out_degree": float(out_degree.mean()),
            "maximum_in_degree": int(in_degree.max()),
            "maximum_out_degree": int(out_degree.max()),
            "root_count": int(roots.sum()),
            # count edges on the longest directed path, rather than vertices
            "longest_directed_path": int(nx.dag_longest_path_length(graph))
        })

        for sample_size in sample_sizes:
            for noise in noise_distributions:
                data = np.load(f"datasets/data_{graph_type}_{nodes}_{sample_size}_{noise}.npy")
                assert data.shape == (sample_size, nodes)
                assert np.isfinite(data).all()
                # calculate skewness and excess kurtosis per column with bias correction
                skewness = stats.skew(data, axis=0, bias=False)
                kurtosis = stats.kurtosis(data, axis=0, fisher=True, bias=False)
                # calculate Pearson correlations between columns
                correlation = np.corrcoef(data, rowvar=False)
                # select each distinct variable pair once, excluding the diagonal
                pairs = np.triu_indices(nodes, k=1)
                dataset_metrics.append({
                    "graph_type": graph_type,
                    "node_count": nodes,
                    "sample_size": sample_size,
                    "noise_distribution": noise,
                    "average_absolute_column_mean": float(np.abs(data.mean(axis=0)).mean()),
                    "average_column_std": float(data.std(axis=0, ddof=1).mean()),
                    "average_absolute_skewness": float(np.abs(skewness).mean()),
                    "average_excess_kurtosis": float(kurtosis.mean()),
                    "average_absolute_correlation": float(np.abs(correlation[pairs]).mean()),
                    "minimum_value": float(data.min()),
                    "maximum_value": float(data.max()),
                    "average_root_excess_kurtosis": float(kurtosis[roots].mean())
                })

assert len(graph_metrics) == 8
assert len(dataset_metrics) == 72
for filename, rows in [("graph_metrics.csv", graph_metrics),
                       ("dataset_metrics.csv", dataset_metrics)]:
    with open(f"results/{filename}", "w", newline="") as file:
        # write named columns and one dictionary of metrics per CSV row
        writer = csv.DictWriter(file, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

# graph structures: columns are graph types, rows are node counts
fig, axes = plt.subplots(2, 4, figsize=(18, 9), layout="constrained")
for row, nodes in enumerate(node_counts):
    for column, graph_type in enumerate(graph_types):
        graph = graphs[(graph_type, nodes)]
        node_colors = []
        for node in graph.nodes:
            if graph.in_degree(node) == 0:
                node_colors.append("#E5A33E")
            else:
                node_colors.append("#65A9CF")
        positions = {}
        # group nodes into layers so every parent appears before its children
        for layer, layer_nodes in enumerate(nx.topological_generations(graph)):
            for index, node in enumerate(layer_nodes):
                height = 0
                if len(layer_nodes) > 1:
                    height = index / (len(layer_nodes) - 1) - 0.5
                positions[node] = (layer, height)
        ax = axes[row, column]
        nx.draw_networkx(graph, pos=positions, ax=ax, node_color=node_colors,
                         node_size=150 if nodes == 25 else 90, font_size=6,
                         edge_color="#62717E", width=0.6, alpha=0.9,
                         arrowsize=8)
        ax.set_title(f"{graph_type} · {nodes} nodes · {graph.number_of_edges()} edges")
        ax.set_axis_off()
fig.suptitle("Ground-truth DAGs | Orange nodes are roots; arrows run from left to right\n"
             "Nodes are arranged in topological layers", fontsize=15)
fig.savefig("results/graph_structures.png", dpi=180)
plt.close(fig)

# compare in-degree, out-degree, and total-degree frequencies
fig, axes = plt.subplots(2, 3, figsize=(15, 8), sharex=True, sharey=True, layout="constrained")
degree_names = ["In-degree", "Out-degree", "Total degree"]
maximum_degree = 0
for row, nodes in enumerate(node_counts):
    for index, graph_type in enumerate(graph_types):
        dag = np.load(f"datasets/dag_{graph_type}_{nodes}.npy")
        in_degree = dag.sum(axis=0).astype(int)
        out_degree = dag.sum(axis=1).astype(int)
        degrees = [in_degree, out_degree, in_degree + out_degree]
        for column in range(3):
            # count the number of nodes at each integer degree
            counts = np.bincount(degrees[column])
            maximum_degree = max(maximum_degree, len(counts) - 1)
            ax = axes[row, column]
            ax.plot(np.arange(len(counts)), counts / nodes, "o-", markersize=3,
                    linewidth=1.3, color=colors[index], label=graph_type)
            ax.set_title(f"{nodes} nodes · {degree_names[column]}")
            ax.set_xlabel(degree_names[column])
            ax.set_ylabel("Fraction of nodes")
            ax.grid(alpha=0.2)
for ax in axes.flat:
    ax.set_xlim(-0.5, maximum_degree + 0.5)
    ax.legend(fontsize=8)
fig.suptitle("Degree distributions | Each point is an observed integer degree", fontsize=15)
fig.savefig("results/degree_distributions.png", dpi=180)
plt.close(fig)

# use the same representative graph for all three noise histograms
dag = np.load("datasets/dag_ER1_50.npy")
roots = dag.sum(axis=0) == 0
root_observations = []
histogram_limit = 3
for noise in noise_distributions:
    data = np.load(f"datasets/data_ER1_50_2000_{noise}.npy")
    # combine root columns only for the histogram, not for CSV kurtosis metrics
    values = data[:, roots].ravel()
    root_observations.append(values)
    histogram_limit = max(histogram_limit, int(np.ceil(np.abs(values).max())))
bins = np.linspace(-histogram_limit, histogram_limit, 101)
x = np.linspace(-histogram_limit, histogram_limit, 2000)
fig, axes = plt.subplots(1, 3, figsize=(15, 4.5), sharex=True, sharey=True, layout="constrained")
for index, noise in enumerate(noise_distributions):
    ax = axes[index]
    ax.hist(root_observations[index], bins=bins, density=True, color=colors[index],
            alpha=0.65, label="Observed roots")
    # evaluate theoretical unit-variance probability densities for comparison
    if noise == "gaussian":
        density = stats.norm.pdf(x)
    elif noise == "laplace":
        density = stats.laplace.pdf(x, scale=1 / np.sqrt(2))
    else:
        density = stats.uniform.pdf(x, loc=-np.sqrt(3), scale=2 * np.sqrt(3))
    ax.plot(x, density, color="#263746", linewidth=1.7, label="Theoretical density")
    ax.set_title(noise.capitalize())
    ax.set_xlabel("Standardized root observation")
    ax.set_ylabel("Probability density")
    ax.legend(fontsize=9)
fig.suptitle(f"Root-node noise | ER1, 50 nodes, 2,000 samples, {roots.sum()} roots\n"
             "Root observations are centered and scaled internally", fontsize=14)
fig.savefig("results/noise_distributions.png", dpi=180)
plt.close(fig)

theoretical_kurtosis = [0, 3, -1.2]
fig, axes = plt.subplots(1, 3, figsize=(15, 5), sharey=True, layout="constrained")
for index, noise in enumerate(noise_distributions):
    graph_values = []
    ax = axes[index]
    for graph_type in graph_types:
        for nodes in node_counts:
            values = []
            for sample_size in sample_sizes:
                for metrics in dataset_metrics:
                    if (metrics["graph_type"] == graph_type and metrics["node_count"] == nodes
                            and metrics["sample_size"] == sample_size
                            and metrics["noise_distribution"] == noise):
                        values.append(metrics["average_root_excess_kurtosis"])
            graph_values.append(values)
            ax.plot(sample_sizes, values, color=colors[index], alpha=0.25, linewidth=1)
    ax.plot(sample_sizes, np.mean(graph_values, axis=0), "o-", color=colors[index],
            linewidth=2.5, label="Mean across 8 graphs")
    ax.axhline(theoretical_kurtosis[index], color="#263746", linestyle="--",
               label=f"Theoretical: {theoretical_kurtosis[index]}")
    ax.set_title(noise.capitalize())
    ax.set_xticks(sample_sizes)
    ax.set_xlabel("Sample size (nested prefixes)")
    ax.set_ylabel("Average root excess kurtosis")
    ax.grid(alpha=0.2)
    ax.legend(fontsize=9)
fig.suptitle("Root-node excess kurtosis | Thin lines show individual graphs\n"
             "Each root is measured separately; graph averages receive equal weight", fontsize=14)
fig.savefig("results/noise_kurtosis.png", dpi=180)
plt.close(fig)

fig, axes = plt.subplots(1, 4, figsize=(16, 4.5), layout="constrained")
for index, graph_type in enumerate(graph_types):
    data = np.load(f"datasets/data_{graph_type}_25_2000_gaussian.npy")
    correlation = np.corrcoef(data, rowvar=False)
    ax = axes[index]
    heatmap = ax.imshow(correlation, vmin=-1, vmax=1, cmap="RdBu_r", origin="lower")
    ax.set_title(graph_type)
    ax.set_xlabel("Variable index")
    ax.set_ylabel("Variable index")
    ax.set_xticks([0, 6, 12, 18, 24])
    ax.set_yticks([0, 6, 12, 18, 24])
# share one color scale across all four correlation matrices
fig.colorbar(heatmap, ax=axes, shrink=0.8, label="Pearson correlation")
fig.suptitle("Correlation matrices | 25 nodes · 2,000 samples · Gaussian noise", fontsize=15)
fig.savefig("results/correlation_heatmaps.png", dpi=180)
plt.close(fig)

print("Analyzed eight DAGs and 72 datasets; saved two CSV tables and five figures in results/")
print("Density uses directed edges / (nodes * (nodes - 1)); longest paths are measured in edges.")
print("Standard deviations use ddof=1; skewness and excess kurtosis use bias correction.")
print("Root kurtosis is averaged over individual root columns, not pooled observations.")
print("Only filenames containing graph, node count, sample size, and noise were analyzed; legacy datasets were excluded.")
