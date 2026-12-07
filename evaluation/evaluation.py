import math

import numpy as np
import torch
from sklearn.metrics import roc_auc_score


def eval_anomaly_node_detection(model, data, batch_size, n_neighbors, device):
    pred_score = np.zeros(len(data.sources))
    pred_mask = np.zeros(len(data.sources), dtype=bool)

    num_instance = len(data.sources)
    num_batch = math.ceil(num_instance / batch_size)

    with torch.no_grad():
        model.eval()

        for k in range(num_batch):
            s_idx = k * batch_size
            e_idx = min(num_instance, s_idx + batch_size)

            sources_batch = torch.from_numpy(data.sources[s_idx:e_idx]).long().to(device)
            destinations_batch = torch.from_numpy(data.destinations[s_idx:e_idx]).long().to(device)
            timestamps_batch = torch.from_numpy(data.timestamps[s_idx:e_idx]).float().to(device)

            src_neighbors_batch_np, _, src_neighbors_time_batch_np = (
                model.neighbor_finder.get_temporal_neighbor(
                    data.sources[s_idx:e_idx], data.timestamps[s_idx:e_idx], n_neighbors
                )
            )
            dst_neighbors_batch_np, _, dst_neighbors_time_batch_np = (
                model.neighbor_finder.get_temporal_neighbor(
                    data.destinations[s_idx:e_idx], data.timestamps[s_idx:e_idx], n_neighbors
                )
            )
            src_neighbors_batch = torch.from_numpy(src_neighbors_batch_np).long().to(device)
            dst_neighbors_batch = torch.from_numpy(dst_neighbors_batch_np).long().to(device)
            src_neighbors_time_batch = torch.from_numpy(src_neighbors_time_batch_np).long().to(device)
            dst_neighbors_time_batch = torch.from_numpy(dst_neighbors_time_batch_np).long().to(device)

            positive_memory_score_t, drift_score_t, _, _ = model.compute_anomaly_score(
                sources_batch,
                destinations_batch,
                timestamps_batch,
                src_neighbors_batch,
                dst_neighbors_batch,
                src_neighbors_time_batch,
                dst_neighbors_time_batch,
                n_neighbors,
            )
            positive_memory_score = positive_memory_score_t.reshape(-1).cpu().numpy()
            drift_score = drift_score_t.reshape(-1).cpu().numpy()

            pred_score[s_idx:e_idx] = (-drift_score - positive_memory_score + 2)

        auc_roc = roc_auc_score(data.labels, pred_score)
        return auc_roc, pred_score, pred_mask
