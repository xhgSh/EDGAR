import numpy as np
import torch
import torch.nn.functional as F
from tqdm import tqdm


def scatter_mean(src, index, dim_size=None):
    if dim_size is None:
        dim_size = int(index.max().item()) + 1 if index.numel() > 0 else 0
    out = torch.zeros(dim_size, *src.shape[1:], device=src.device, dtype=src.dtype)
    count = torch.zeros(dim_size, device=src.device, dtype=src.dtype)
    out.index_add_(0, index, src)
    count.index_add_(0, index, torch.ones(index.size(0), device=src.device, dtype=src.dtype))
    count = count.clamp(min=1)
    while count.dim() < out.dim():
        count = count.unsqueeze(-1)
    return out / count


def scatter_max(src, index, dim_size=None):
    if dim_size is None:
        dim_size = int(index.max().item()) + 1 if index.numel() > 0 else 0
    out = src.new_full((dim_size,), float('-inf'))
    if src.numel() == 0:
        return torch.zeros(dim_size, device=src.device, dtype=src.dtype)
    perm = torch.argsort(src)
    out.index_copy_(0, index[perm], src[perm])
    out = torch.where(torch.isinf(out), torch.zeros_like(out), out)
    return out


def get_neighbor_finder(data, uniform=False, max_node_idx=None):
    max_node_idx = max(data.sources.max(), data.destinations.max()) if max_node_idx is None else max_node_idx
    adj_list = [[] for _ in range(max_node_idx + 1)]
    for source, destination, edge_idx, timestamp in zip(
        data.sources, data.destinations, data.edge_idxs, data.timestamps
    ):
        adj_list[source].append((destination, edge_idx, timestamp))
        adj_list[destination].append((source, edge_idx, timestamp))
    return NeighborFinder(adj_list, uniform=uniform)


class NeighborFinder:
    def __init__(self, adj_list, uniform=False, seed=None):
        self.node_to_neighbors = []
        self.node_to_edge_idxs = []
        self.node_to_edge_timestamps = []

        for neighbors in adj_list:
            sorted_neighbors = sorted(neighbors, key=lambda x: x[2])
            self.node_to_neighbors.append(np.array([x[0] for x in sorted_neighbors]))
            self.node_to_edge_idxs.append(np.array([x[1] for x in sorted_neighbors]))
            self.node_to_edge_timestamps.append(np.array([x[2] for x in sorted_neighbors]))
        self.uniform = uniform

        if seed is not None:
            self.seed = seed
            self.random_state = np.random.RandomState(self.seed)

    def find_before(self, src_idx, cut_time):
        i = np.searchsorted(self.node_to_edge_timestamps[src_idx], cut_time)
        return (
            self.node_to_neighbors[src_idx][:i],
            self.node_to_edge_idxs[src_idx][:i],
            self.node_to_edge_timestamps[src_idx][:i],
        )

    def get_temporal_neighbor_tqdm(self, source_nodes, timestamps, n_neighbors=20):
        assert len(source_nodes) == len(timestamps)
        tmp_n_neighbors = n_neighbors if n_neighbors > 0 else 1
        neighbors = np.zeros((len(source_nodes), tmp_n_neighbors)).astype(np.int32)
        edge_times = np.zeros((len(source_nodes), tmp_n_neighbors)).astype(np.float32)
        edge_idxs = np.zeros((len(source_nodes), tmp_n_neighbors)).astype(np.int32)

        for i, (source_node, timestamp) in tqdm(enumerate(zip(source_nodes, timestamps))):
            source_neighbors, source_edge_idxs, source_edge_times = self.find_before(
                source_node, timestamp
            )

            if len(source_neighbors) > 0 and n_neighbors > 0:
                if self.uniform:
                    sampled_idx = np.random.randint(0, len(source_neighbors), n_neighbors)
                    neighbors[i, :] = source_neighbors[sampled_idx]
                    edge_times[i, :] = source_edge_times[sampled_idx]
                    edge_idxs[i, :] = source_edge_idxs[sampled_idx]
                    pos = edge_times[i, :].argsort()
                    neighbors[i, :] = neighbors[i, :][pos]
                    edge_times[i, :] = edge_times[i, :][pos]
                    edge_idxs[i, :] = edge_idxs[i, :][pos]
                else:
                    source_edge_times = source_edge_times[-n_neighbors:]
                    source_neighbors = source_neighbors[-n_neighbors:]
                    source_edge_idxs = source_edge_idxs[-n_neighbors:]
                    assert len(source_neighbors) <= n_neighbors
                    assert len(source_edge_times) <= n_neighbors
                    assert len(source_edge_idxs) <= n_neighbors
                    neighbors[i, n_neighbors - len(source_neighbors):] = source_neighbors
                    edge_times[i, n_neighbors - len(source_edge_times):] = source_edge_times
                    edge_idxs[i, n_neighbors - len(source_edge_idxs):] = source_edge_idxs

        return neighbors, edge_idxs, edge_times

    def get_temporal_neighbor(self, source_nodes, timestamps, n_neighbors=20):
        assert len(source_nodes) == len(timestamps)
        tmp_n_neighbors = n_neighbors if n_neighbors > 0 else 1
        neighbors = np.zeros((len(source_nodes), tmp_n_neighbors)).astype(np.int32)
        edge_times = np.zeros((len(source_nodes), tmp_n_neighbors)).astype(np.float32)
        edge_idxs = np.zeros((len(source_nodes), tmp_n_neighbors)).astype(np.int32)

        for i, (source_node, timestamp) in enumerate(zip(source_nodes, timestamps)):
            source_neighbors, source_edge_idxs, source_edge_times = self.find_before(
                source_node, timestamp
            )

            if len(source_neighbors) > 0 and n_neighbors > 0:
                if self.uniform:
                    sampled_idx = np.random.randint(0, len(source_neighbors), n_neighbors)
                    neighbors[i, :] = source_neighbors[sampled_idx]
                    edge_times[i, :] = source_edge_times[sampled_idx]
                    edge_idxs[i, :] = source_edge_idxs[sampled_idx]
                    pos = edge_times[i, :].argsort()
                    neighbors[i, :] = neighbors[i, :][pos]
                    edge_times[i, :] = edge_times[i, :][pos]
                    edge_idxs[i, :] = edge_idxs[i, :][pos]
                else:
                    source_edge_times = source_edge_times[-n_neighbors:]
                    source_neighbors = source_neighbors[-n_neighbors:]
                    source_edge_idxs = source_edge_idxs[-n_neighbors:]
                    assert len(source_neighbors) <= n_neighbors
                    assert len(source_edge_times) <= n_neighbors
                    assert len(source_edge_idxs) <= n_neighbors
                    neighbors[i, n_neighbors - len(source_neighbors):] = source_neighbors
                    edge_times[i, n_neighbors - len(source_edge_times):] = source_edge_times
                    edge_idxs[i, n_neighbors - len(source_edge_idxs):] = source_edge_idxs

        return neighbors, edge_idxs, edge_times


def cosine_similarity(z1, z2):
    z1 = F.normalize(z1)
    z2 = F.normalize(z2)
    return torch.mm(z1, z2.t())
