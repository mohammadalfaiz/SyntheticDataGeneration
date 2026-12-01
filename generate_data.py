import os

import numpy as np
from iscm import graph_sampler, data_sampler
from iscm.graph_utils import topo_sort
from iscm.mechanisms.linear import linear_mechanism

graph_rng = np.random.default_rng(seed=0)

node_counts = [25, 50]
graph_types = ["ER1", "ER4", "SF1", "SF4"]
sample_sizes = [500, 1000, 2000]
noise_distributions = ["gaussian", "laplace", "uniform"]
max_sample_size = 2000

# create the output directory if it does not already exist
os.makedirs("datasets", exist_ok=True)

for graph_type in graph_types:
    edges_per_node = int(graph_type[-1])

    for nodes in node_counts:
        # ER1 and ER4 have expected edge counts of nodes and 4 * nodes
        if graph_type.startswith("ER"):
            graph = graph_sampler.sample_erdos_renyi(
                num_nodes=nodes,
                edges_per_node=edges_per_node,
                weight_range=(0.5, 2.0),
                rng=graph_rng
            )
        else:
            # sample a preferential-attachment graph, then orient it as a DAG
            graph = graph_sampler.sample_scale_free(
                num_nodes=nodes,
                edges_per_node=edges_per_node,
                direct_graph_post_sampling=True,
                weight_range=(0.5, 2.0),
                rng=graph_rng
            )

        # export binary adjacency: dag[i, j] = 1 means an edge from i to j
        dag = graph.get_matrix_representation(boolean=True)
        np.save(f"datasets/dag_{graph_type}_{nodes}.npy", dag)
        weights = graph.get_matrix_representation()

        for noise_distribution in noise_distributions:
            # combine seed 0 with graph and noise identifiers for separate data streams
            data_rng = np.random.default_rng(seed=[
                0, graph_types.index(graph_type), nodes,
                noise_distributions.index(noise_distribution)
            ])

            if noise_distribution == "laplace":
                # iSCM only supports Gaussian and Uniform noise natively
                data = np.zeros((max_sample_size, nodes))
                all_generated = {}
                # visit parents before their children
                for node in topo_sort(graph):
                    # Laplace(0, 1/sqrt(2)) has mean 0 and variance 1
                    noise = data_rng.laplace(loc=0, scale=1 / np.sqrt(2),
                                             size=max_sample_size)
                    # add weighted parent values to this node's noise using iSCM
                    generated = linear_mechanism(node, all_generated, noise, graph)
                    # match iSCM's internal standardization before sampling children
                    all_generated[node] = (generated - np.mean(generated)) / np.std(generated, ddof=1)
                    data[:, node] = all_generated[node]
            else:
                data = data_sampler.sample_linear(
                    graph=graph,
                    sample_size=max_sample_size,
                    noise_variance=1.0,
                    noise_distribution=noise_distribution,
                    standardization="internal",
                    rng=data_rng
                )

            assert np.array_equal(weights, graph.get_matrix_representation()), "Graph weights changed"
            for sample_size in sample_sizes:
                # keep exact prefixes; do not standardize the smaller subsets again
                np.save(f"datasets/data_{graph_type}_{nodes}_{sample_size}_{noise_distribution}.npy",
                        data[:sample_size])
            print(f"Generated {graph_type}, {nodes} nodes, {noise_distribution}: "
                  f"sample sizes {sample_sizes}")
