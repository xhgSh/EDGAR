import torch
from torch import nn
from model.temporal_attention_EDGAR import TemporalAttentionLayer_recovery
from model.time_encoding import GapFreqEncode


class EmbeddingModule(nn.Module):
    def __init__(
        self,
        memory,
        neighbor_finder,
        time_encoder,
        n_layers,
        n_node_features,
        n_edge_features,
        n_time_features,
        embedding_dimension,
        device,
        dropout,
    ):
        super(EmbeddingModule, self).__init__()
        self.memory = memory
        self.neighbor_finder = neighbor_finder
        self.time_encoder = time_encoder
        self.n_layers = n_layers
        self.n_node_features = n_node_features
        self.n_edge_features = n_edge_features
        self.n_time_features = n_time_features
        self.dropout = dropout
        self.embedding_dimension = embedding_dimension
        self.device = device


class GraphEmbedding(EmbeddingModule):
    def __init__(
        self,
        memory,
        neighbor_finder,
        time_encoder,
        n_layers,
        n_node_features,
        n_edge_features,
        n_time_features,
        embedding_dimension,
        device,
        n_heads=2,
        dropout=0.1,
        use_memory=True,
        freq_encoder=None,
    ):
        super(GraphEmbedding, self).__init__(
            memory,
            neighbor_finder,
            time_encoder,
            n_layers,
            n_node_features,
            n_edge_features,
            n_time_features,
            embedding_dimension,
            device,
            dropout,
        )
        self.use_memory = use_memory
        self.device = device
        self.memory_dropout = dropout
        self.freq_encoder = freq_encoder

    def compute_recovery_memory_embedding(
        self,
        memory,
        source_nodes,
        timestamps,
        neighbors,
        neighbors_time,
        n_layers,
        n_neighbors=20,
        source_last_update=None,
        neighbor_node_features=None,
        cooccur_encoder=None,
    ):
        assert n_layers >= 0
        if source_last_update is None:
            raise ValueError('source_last_update is required for V time encoding')
        if neighbor_node_features is None:
            raise ValueError('neighbor_node_features (node emb) are required for K/V')
        if cooccur_encoder is None:
            raise ValueError('cooccur_encoder is required')
        if self.freq_encoder is None:
            raise ValueError('freq_encoder is required')

        batch_size = len(source_nodes)
        timestamps_torch = timestamps.unsqueeze(dim=1)

        pad_mask = neighbors == 0

        source_nodes_time_embedding = self.time_encoder(torch.zeros_like(timestamps_torch))
        neighbor_emb = neighbor_node_features.view(batch_size, n_neighbors, -1)

        key_deltas = timestamps.unsqueeze(dim=1) - neighbors_time
        key_time_embeddings = self.time_encoder(key_deltas)

        val_deltas = neighbors_time - source_last_update.unsqueeze(dim=1)
        val_time_embeddings = self.time_encoder(val_deltas)

        gaps, gap_mask = GapFreqEncode.inter_event_gaps(neighbors_time, pad_mask)
        h_f = self.freq_encoder(gaps, gap_mask)
        src_freq = h_f.unsqueeze(1)
        neighbor_freq = h_f.unsqueeze(1).expand(-1, n_neighbors, -1)

        ids_exp = neighbors.unsqueeze(2)
        ids_row = neighbors.unsqueeze(1)
        match = (ids_exp == ids_row) & (ids_exp != 0)
        neighbor_counts = match.float().sum(dim=2)
        neighbor_cooccur = cooccur_encoder(neighbor_counts)

        mask = pad_mask
        if self.training:
            memory_mask = (torch.rand(mask.size()) < self.memory_dropout).to(self.device)
            mask = torch.logical_or(mask, memory_mask)

        recovery_emb, query_emb = self.aggregate(
            n_layers,
            source_nodes_time_embedding,
            src_freq,
            neighbor_emb,
            neighbor_cooccur,
            key_time_embeddings,
            neighbor_freq,
            neighbor_emb,
            val_time_embeddings,
            mask,
        )
        return recovery_emb, query_emb

    def aggregate(self, *args, **kwargs):
        return None


class GraphAttentionEmbedding_recovery(GraphEmbedding):
    def __init__(
        self,
        memory,
        neighbor_finder,
        time_encoder,
        n_layers,
        n_node_features,
        n_edge_features,
        n_time_features,
        embedding_dimension,
        device,
        n_heads=2,
        dropout=0.1,
        use_memory=True,
        freq_encoder=None,
    ):
        super(GraphAttentionEmbedding_recovery, self).__init__(
            memory,
            neighbor_finder,
            time_encoder,
            n_layers,
            n_node_features,
            n_edge_features,
            n_time_features,
            embedding_dimension,
            device,
            n_heads,
            dropout,
            use_memory,
            freq_encoder=freq_encoder,
        )

        freq_dim = freq_encoder.dimension if freq_encoder is not None else n_time_features
        self.attention_models = TemporalAttentionLayer_recovery(
            n_node_features=n_node_features,
            n_neighbors_features=n_node_features,
            time_dim=n_time_features,
            cooccur_dim=n_time_features,
            freq_dim=freq_dim,
            n_head=n_heads,
            dropout=dropout,
            output_dimension=n_node_features,
        )

    def aggregate(
        self,
        n_layer,
        source_nodes_time_embedding,
        src_freq,
        neighbor_key_features,
        neighbor_cooccur,
        key_time_embeddings,
        neighbor_freq,
        neighbor_emb,
        val_time_embeddings,
        mask,
    ):
        source_embedding, _, query_emb = self.attention_models(
            source_nodes_time_embedding,
            src_freq,
            neighbor_key_features,
            neighbor_cooccur,
            key_time_embeddings,
            neighbor_freq,
            neighbor_emb,
            val_time_embeddings,
            mask,
        )
        return source_embedding, query_emb


def get_embedding_module(
    module_type,
    memory,
    neighbor_finder,
    time_encoder,
    n_layers,
    n_node_features,
    n_edge_features,
    n_time_features,
    embedding_dimension,
    device,
    n_heads=2,
    dropout=0.1,
    n_neighbors=None,
    use_memory=True,
    freq_encoder=None,
):
    if module_type == 'graph_attention_recovery':
        return GraphAttentionEmbedding_recovery(
            memory=memory,
            neighbor_finder=neighbor_finder,
            time_encoder=time_encoder,
            n_layers=n_layers,
            n_node_features=n_node_features,
            n_edge_features=n_edge_features,
            n_time_features=n_time_features,
            embedding_dimension=embedding_dimension,
            device=device,
            n_heads=n_heads,
            dropout=dropout,
            use_memory=use_memory,
            freq_encoder=freq_encoder,
        )
    raise ValueError('Embedding Module {} not supported'.format(module_type))
