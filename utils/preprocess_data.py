import numpy as np
import pandas as pd
from pathlib import Path
import argparse


def preprocess(data_name):
    u_list, i_list, ts_list, label_list = [], [], [], []
    idx_list = []

    with open(data_name) as f:
        next(f)
        for idx, line in enumerate(f):
            e = line.strip().split(',')
            u_list.append(int(e[0]))
            i_list.append(int(e[1]))
            ts_list.append(float(e[2]))
            label_list.append(float(e[3]))
            idx_list.append(idx)

    return pd.DataFrame({
        'u': u_list,
        'i': i_list,
        'ts': ts_list,
        'label': label_list,
        'idx': idx_list,
    })


def reindex_with_node_id_map(df, bipartite=False):
    new_df = df.copy()
    if bipartite:
        n_unique_src = len(set(new_df.u))
        n_unique_dst = len(set(new_df.i))
        node_id_map = {}
        counter = 0
        for src in new_df.u:
            if src not in node_id_map:
                node_id_map[src] = counter
                counter += 1
        assert counter == n_unique_src
        new_df.i = new_df.i + new_df.u.max() + 1

        for dst in new_df.i:
            if dst not in node_id_map:
                node_id_map[dst] = counter
                counter += 1

        new_df.u = new_df.u.apply(lambda x: node_id_map[x])
        new_df.i = new_df.i.apply(lambda x: node_id_map[x])

        assert new_df.u.max() - new_df.u.min() + 1 == n_unique_src
        assert new_df.i.max() - new_df.i.min() + 1 == n_unique_dst
        assert new_df.u.max() + 1 == new_df.i.min()

        new_df.u += 1
        new_df.i += 1
        new_df.idx += 1
    else:
        n_unique_nodes = len(set(new_df.u) | set(new_df.i))
        node_id_map = {}
        counter = 0
        for i in range(len(new_df.u)):
            if new_df.u[i] not in node_id_map:
                node_id_map[new_df.u[i]] = counter
                counter += 1
            if new_df.i[i] not in node_id_map:
                node_id_map[new_df.i[i]] = counter
                counter += 1

        new_df.u = new_df.u.apply(lambda x: node_id_map[x])
        new_df.i = new_df.i.apply(lambda x: node_id_map[x])
        assert counter == n_unique_nodes
        assert len(set(new_df.u) | set(new_df.i)) == n_unique_nodes
        print(counter, new_df.u.max(), new_df.i.max())

        new_df.u += 1
        new_df.i += 1
        new_df.idx += 1
    return new_df


def run(data_name, bipartite=True):
    Path('data/').mkdir(parents=True, exist_ok=True)
    path = './data/{}.csv'.format(data_name)
    out_df = './data/ml_{}.csv'.format(data_name)
    out_feat = './data/ml_{}.npy'.format(data_name)
    out_node_feat = './data/ml_{}_node.npy'.format(data_name)

    df = preprocess(path)
    new_df = reindex_with_node_id_map(df, bipartite)
    max_idx = max(new_df.u.max(), new_df.i.max())
    zero_feat = np.zeros((max_idx + 1, 172))
    zero_edge_feat = np.zeros((len(new_df), 172))

    new_df.to_csv(out_df)
    np.save(out_feat, zero_edge_feat)
    np.save(out_node_feat, zero_feat)
    print('Saved preprocessed data to {}'.format(out_df))


if __name__ == '__main__':
    parser = argparse.ArgumentParser('Data preprocessing for EDGAR')
    parser.add_argument(
        '--data',
        type=str,
        default='wikipedia',
        choices=['wikipedia', 'reddit', 'bitcoinalpha', 'bitcoinotc'],
    )
    parser.add_argument('--bipartite', action='store_true')
    args = parser.parse_args()

    bipartite = args.bipartite or (args.data in ('wikipedia', 'reddit'))
    run(args.data, bipartite=bipartite)
