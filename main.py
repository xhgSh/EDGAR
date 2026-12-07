import math
import logging
import time
import sys
import random
import argparse
from pathlib import Path

import torch
import numpy as np
from tqdm import tqdm

from model.EDGAR_TGN import EDGAR_TGN
from utils.utils import get_neighbor_finder
from utils.data_processing import get_data_node_classification
from evaluation.evaluation import eval_anomaly_node_detection


def _get_train_neighbors(train_ngh_finder, train_data, n_degree):
    src_neighbors, _, src_neighbors_time = train_ngh_finder.get_temporal_neighbor_tqdm(
        train_data.sources, train_data.timestamps, n_degree
    )
    dst_neighbors, _, dst_neighbors_time = train_ngh_finder.get_temporal_neighbor_tqdm(
        train_data.destinations, train_data.timestamps, n_degree
    )
    return src_neighbors, dst_neighbors, src_neighbors_time, dst_neighbors_time


def _compute_dwa_weights(prev_losses, prev2_losses, prior, temperature=2.0):
    ratios = prev_losses / np.maximum(prev2_losses, 1e-12)
    scaled = ratios / temperature
    scaled = scaled - np.max(scaled)
    exp_s = np.exp(scaled)
    dwa_w = len(prior) * exp_s / np.sum(exp_s)
    raw_w = prior * dwa_w
    return raw_w * (np.sum(prior) / np.sum(raw_w))


def run_experiment(
    data_name,
    lr,
    n_epoch,
    seed,
    train_data,
    test_data,
    full_data,
    train_ngh_finder,
    full_ngh_finder,
    src_neighbors,
    dst_neighbors,
    src_neighbors_time,
    dst_neighbors_time,
    device,
    logger,
):
    batch_size = 300
    if data_name == 'reddit':
        batch_size = 100
    n_degree = 40
    dwa_T = 2.0
    card_pow = 1.2
    cos_pow = 3.0
    eta_min_ratio = 0.05

    # Asymmetry-aware DWA loss weights
    n_src_u = len(set(train_data.sources))
    n_dst_u = len(set(train_data.destinations))
    card_prior = np.array(
        [
            min(1.0, n_dst_u / max(n_src_u, 1)) ** card_pow,
            min(1.0, n_src_u / max(n_dst_u, 1)) ** card_pow,
            1.0,
            1.0,
        ],
        dtype=np.float64,
    )

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    logger.info('seed={}'.format(seed))

    model = EDGAR_TGN(
        neighbor_finder=train_ngh_finder,
        n_nodes=full_data.n_unique_nodes,
        n_edges=full_data.n_interactions,
        device=device,
        n_layers=1,
        n_heads=2,
        dropout=0.1,
        message_dimension=128,
        memory_dimension=256,
        n_neighbors=n_degree,
        memory_agg_type='TGAT',
        negative_memory_type='train',
        message_updater='mlp',
        memory_updater='gru',
        src_reg_factor=card_prior[0],
        dst_reg_factor=card_prior[1],
        data_name=data_name,
    ).to(device)
    model.set_loss_weights(card_prior)

    train_sources = torch.from_numpy(train_data.sources).long().to(device)
    train_destinations = torch.from_numpy(train_data.destinations).long().to(device)
    train_timestamps = torch.from_numpy(train_data.timestamps).float().to(device)
    train_src_neighbors = torch.from_numpy(src_neighbors).long().to(device)
    train_dst_neighbors = torch.from_numpy(dst_neighbors).long().to(device)
    train_src_neighbors_time = torch.from_numpy(src_neighbors_time).long().to(device)
    train_dst_neighbors_time = torch.from_numpy(dst_neighbors_time).long().to(device)

    num_instance = len(train_data.sources)
    num_batch = math.ceil(num_instance / batch_size)

    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=0.0001)
    # Power-cosine learning rate schedule
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer,
        lr_lambda=lambda ep: eta_min_ratio
        + (1.0 - eta_min_ratio) * (0.5 * (1.0 + math.cos(math.pi * ep / n_epoch))) ** cos_pow,
    )

    negative_train_nodes = torch.from_numpy(
        np.array(list(set(train_data.destinations) | set(train_data.sources)))
    ).long().to(device)

    val_aucs = []
    epoch_loss_hist = []
    weights = card_prior.copy()
    for epoch in range(n_epoch):
        model.memory.__init_memory__()
        model.set_neighbor_finder(train_ngh_finder)
        if epoch >= 2:
            weights = _compute_dwa_weights(
                epoch_loss_hist[-1], epoch_loss_hist[-2], card_prior, temperature=dwa_T
            )
        model.set_loss_weights(weights)
        m_loss = []
        ep_comp_losses = np.zeros(4, dtype=np.float64)

        for k in tqdm(range(num_batch), desc='epoch {}'.format(epoch)):
            optimizer.zero_grad()
            s_idx = k * batch_size
            e_idx = min(num_instance, s_idx + batch_size)

            _, _, _, _, contrastive_loss = model.compute_node_diff_score(
                train_sources[s_idx:e_idx],
                train_destinations[s_idx:e_idx],
                train_timestamps[s_idx:e_idx],
                train_src_neighbors[s_idx:e_idx],
                train_dst_neighbors[s_idx:e_idx],
                train_src_neighbors_time[s_idx:e_idx],
                train_dst_neighbors_time[s_idx:e_idx],
                n_degree,
                negative_train_nodes,
            )
            contrastive_loss.backward()
            optimizer.step()
            m_loss.append(contrastive_loss.item())
            ep_comp_losses += np.array(model.last_component_losses, dtype=np.float64)
            model.memory.detach_memory()

        ep_comp_losses /= max(num_batch, 1)
        epoch_loss_hist.append(ep_comp_losses)
        scheduler.step()
        model.set_neighbor_finder(full_ngh_finder)

        val_auc, _, _ = eval_anomaly_node_detection(
            model,
            test_data,
            batch_size,
            n_neighbors=n_degree,
            device=device,
        )
        mean_loss = sum(m_loss) / max(len(m_loss), 1)
        logger.info(
            'Epoch {} - mloss: {:.4f} test auc: {:.4f}'.format(epoch, mean_loss, val_auc)
        )
        val_aucs.append(val_auc)

    test_auc = val_aucs[-1]
    logger.info('seed={} test auc: {:.4f}'.format(seed, test_auc))

    del model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return test_auc


if __name__ == '__main__':
    parser = argparse.ArgumentParser('EDGAR')
    parser.add_argument(
        '-d', '--data', type=str, default='wikipedia',
        choices=['wikipedia', 'reddit', 'bitcoinalpha', 'bitcoinotc'],
    )
    parser.add_argument('--lr', type=float, default=3e-6)
    parser.add_argument('--n_epoch', type=int, default=10)
    parser.add_argument('--seed', type=int, default=0)

    try:
        args = parser.parse_args()
    except Exception:
        parser.print_help()
        sys.exit(0)

    data_name = args.data
    lr = args.lr
    n_epoch = args.n_epoch
    seed = args.seed

    random.seed(0)
    np.random.seed(0)
    torch.manual_seed(0)

    Path('log/').mkdir(parents=True, exist_ok=True)
    logging.basicConfig(level=logging.INFO)
    logger = logging.getLogger()
    logger.setLevel(logging.DEBUG)
    log_name = 'log/{}_s{}_{}.log'.format(data_name, seed, str(time.time()))
    fh = logging.FileHandler(log_name)
    fh.setLevel(logging.DEBUG)
    ch = logging.StreamHandler()
    ch.setLevel(logging.WARN)
    formatter = logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s')
    fh.setFormatter(formatter)
    ch.setFormatter(formatter)
    logger.addHandler(fh)
    logger.addHandler(ch)

    logger.info('Data Processing')
    full_data, train_data, test_data = get_data_node_classification(
        data_name, training_ratio=0.85
    )

    max_idx = max(full_data.unique_nodes)
    train_ngh_finder = get_neighbor_finder(train_data, uniform=False, max_node_idx=max_idx)
    full_ngh_finder = get_neighbor_finder(full_data, uniform=False, max_node_idx=max_idx)

    device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')

    n_degree = 40
    src_neighbors, dst_neighbors, src_neighbors_time, dst_neighbors_time = _get_train_neighbors(
        train_ngh_finder, train_data, n_degree
    )
    auc = run_experiment(
        data_name=data_name,
        lr=lr,
        n_epoch=n_epoch,
        seed=seed,
        train_data=train_data,
        test_data=test_data,
        full_data=full_data,
        train_ngh_finder=train_ngh_finder,
        full_ngh_finder=full_ngh_finder,
        src_neighbors=src_neighbors,
        dst_neighbors=dst_neighbors,
        src_neighbors_time=src_neighbors_time,
        dst_neighbors_time=dst_neighbors_time,
        device=device,
        logger=logger,
    )
    logger.info('Test end')
    logger.info('final test auc: {:.4f}'.format(auc))
