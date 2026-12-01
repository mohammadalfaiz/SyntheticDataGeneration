import numpy as np
from iscm import graph_generator, graph_sampler, graph_utils

node_counts = [25, 50]
graph_types = ["ER1", "ER4", "SF1", "SF4"]
sample_sizes = [500, 1000, 2000]
noise_distributions = ["gaussian", "laplace", "uniform"]
max_sample_size = 2000
graph_rng = np.random.default_rng(seed=0)
dataset_count = 0

for graph_type in graph_types:
    edges_per_node = int(graph_type[-1])

    for nodes in node_counts:
        dag = np.load(f"datasets/dag_{graph_type}_{nodes}.npy")

        assert dag.shape == (nodes, nodes), "Incorrect DAG dimensions"
        assert ((dag == 0) | (dag == 1)).all(), "DAG must be binary"
        assert (dag.diagonal() == 0).all(), "DAG contains self-loops"

        # reconstruct an iSCM graph from the saved adjacency matrix
        graph = graph_generator.generate_graph_given_matrix(dag)
        # check whether the graph contains a directed cycle
        assert not graph_utils.has_cycles(graph), "Graph contains a cycle"

        # reproduce the weighted graph using only the independent graph RNG
        if graph_type.startswith("ER"):
            weighted_graph = graph_sampler.sample_erdos_renyi(
                num_nodes=nodes, edges_per_node=edges_per_node,
                weight_range=(0.5, 2.0), rng=graph_rng
            )
        else:
            weighted_graph = graph_sampler.sample_scale_free(
                num_nodes=nodes, edges_per_node=edges_per_node,
                direct_graph_post_sampling=True,
                weight_range=(0.5, 2.0), rng=graph_rng
            )
        assert np.array_equal(dag, weighted_graph.get_matrix_representation(boolean=True)), "DAG does not match seed"
        weights = weighted_graph.get_matrix_representation()
        edge_weights = np.abs(weights[weights != 0])
        assert ((edge_weights >= 0.5) & (edge_weights <= 2.0)).all(), "Weights outside range"

        # count nonzero adjacency entries to get the number of directed edges
        edge_count = np.count_nonzero(dag)
        if graph_type.startswith("ER"):
            expected_edges = edges_per_node * nodes
            possible_edges = nodes * (nodes - 1) / 2
            edge_probability = expected_edges / possible_edges
            # ER counts are binomial; allow five standard deviations from the mean
            edge_std = np.sqrt(expected_edges * (1 - edge_probability))
            assert abs(edge_count - expected_edges) <= 5 * edge_std, "Unexpected ER edge count"
            edge_description = f"expected about {expected_edges}"
        else:
            # the first nodes have fewer than edges_per_node existing neighbors
            expected_edges = edges_per_node * nodes - edges_per_node * (edges_per_node + 1) // 2
            assert edge_count == expected_edges, "Incorrect SF edge count"
            edge_description = f"expected exactly {expected_edges}"

        for noise_distribution in noise_distributions:
            full_data = np.load(f"datasets/data_{graph_type}_{nodes}_2000_{noise_distribution}.npy")
            assert full_data.shape == (max_sample_size, nodes), "Incorrect full data dimensions"
            assert np.isfinite(full_data).all(), "Data contains non-finite values"
            # full data is standardized internally; prefixes need not have exact mean 0 or variance 1
            assert np.allclose(full_data.mean(axis=0), 0, atol=1e-12), "Incorrect full data means"
            assert np.allclose(full_data.var(axis=0, ddof=1), 1), "Incorrect full data variances"

            data_rng = np.random.default_rng(seed=[
                0, graph_types.index(graph_type), nodes,
                noise_distributions.index(noise_distribution)
            ])
            # replay each node with the same weighted DAG and the specified unit-variance noise
            for node in graph_utils.topo_sort(weighted_graph):
                if noise_distribution == "gaussian":
                    noise = data_rng.normal(loc=0, scale=1, size=max_sample_size)
                elif noise_distribution == "laplace":
                    # Laplace variance is twice the square of its scale
                    noise = data_rng.laplace(loc=0, scale=1 / np.sqrt(2), size=max_sample_size)
                else:
                    # Uniform(-sqrt(3), sqrt(3)) has mean 0 and variance 1
                    noise = data_rng.uniform(low=-np.sqrt(3), high=np.sqrt(3), size=max_sample_size)
                generated = noise.copy()
                for parent in weighted_graph.get_parents(node):
                    generated += weights[parent, node] * full_data[:, parent]
                expected_column = (generated - generated.mean()) / generated.std(ddof=1)
                assert np.array_equal(full_data[:, node], expected_column), "Data does not match shared weights or noise"

            for sample_size in sample_sizes:
                data = np.load(f"datasets/data_{graph_type}_{nodes}_{sample_size}_{noise_distribution}.npy")
                assert data.shape == (sample_size, nodes), "Incorrect data dimensions"
                assert np.isfinite(data).all(), "Data contains non-finite values"
                assert np.array_equal(data, full_data[:sample_size]), "Data is not an exact prefix"
                dataset_count += 1

        print(f"{graph_type}, {nodes} nodes: DAG {dag.shape}, "
              f"{edge_count} edges ({edge_description}), acyclic; validation passed")

assert dataset_count == 72, "Incorrect number of datasets"
print(f"All {dataset_count} datasets and eight shared DAGs passed validation")
