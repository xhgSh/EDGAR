import torch
from torch import nn


class TemporalAttentionLayer_recovery(torch.nn.Module):
    def __init__(
        self,
        n_node_features,
        n_neighbors_features,
        time_dim,
        cooccur_dim,
        freq_dim,
        output_dimension,
        n_head=2,
        dropout=0.1,
    ):
        super(TemporalAttentionLayer_recovery, self).__init__()

        self.n_head = n_head
        self.feat_dim = n_node_features
        self.time_dim = time_dim
        self.cooccur_dim = cooccur_dim
        self.freq_dim = freq_dim

        self.raw_query_dim = time_dim + freq_dim
        self.query_dim = n_node_features + time_dim
        self.key_dim = n_neighbors_features + cooccur_dim + time_dim + freq_dim
        self.val_dim = n_neighbors_features + time_dim

        if self.query_dim % n_head != 0:
            raise ValueError(
                'query_dim ({}) must be divisible by n_head ({})'.format(self.query_dim, n_head)
            )

        self.query_proj = nn.Linear(self.raw_query_dim, self.query_dim)
        self.multi_head_target = nn.MultiheadAttention(
            embed_dim=self.query_dim,
            kdim=self.key_dim,
            vdim=self.val_dim,
            num_heads=n_head,
            dropout=dropout,
        )
        self.out_proj = nn.Linear(self.query_dim, output_dimension)

    def forward(
        self,
        src_time_features,
        src_freq_features,
        neighbors_key_features,
        neighbors_cooccur_features,
        neighbors_key_time_features,
        neighbors_freq_features,
        neighbors_emb_features,
        neighbors_val_time_features,
        neighbors_padding_mask,
    ):
        if src_freq_features.dim() == 2:
            src_freq_features = src_freq_features.unsqueeze(1)

        query = self.query_proj(
            torch.cat([src_time_features, src_freq_features], dim=2)
        )
        query_vec = query.squeeze(1)
        key = torch.cat(
            [
                neighbors_key_features,
                neighbors_cooccur_features,
                neighbors_key_time_features,
                neighbors_freq_features,
            ],
            dim=2,
        )
        val = torch.cat(
            [neighbors_emb_features, neighbors_val_time_features], dim=2
        )

        query = query.permute(1, 0, 2)
        key = key.permute(1, 0, 2)
        val = val.permute(1, 0, 2)

        invalid_neighborhood_mask = neighbors_padding_mask.all(dim=1, keepdim=True)
        neighbors_padding_mask = neighbors_padding_mask.clone()
        neighbors_padding_mask[invalid_neighborhood_mask.squeeze(), 0] = False

        attn_output, attn_output_weights = self.multi_head_target(
            query=query, key=key, value=val, key_padding_mask=neighbors_padding_mask
        )

        attn_output = attn_output.squeeze(0)
        if attn_output.dim() == 1:
            attn_output = attn_output.unsqueeze(0)
        attn_output_weights = attn_output_weights.squeeze()
        if attn_output_weights.dim() == 1:
            attn_output_weights = attn_output_weights.unsqueeze(0)

        attn_output = attn_output.masked_fill(invalid_neighborhood_mask, 0)
        attn_output_weights = attn_output_weights.masked_fill(invalid_neighborhood_mask, 0)

        return attn_output, attn_output_weights, query_vec
