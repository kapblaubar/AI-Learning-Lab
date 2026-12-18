"""Two residual paths per block, each followed by LayerNorm."""
from torch import nn
from model.attention import MultiHeadAttention
from model.embeddings import EmbeddingLayer
from model.feed_forward import FeedForward
from model.layer_norm import LayerNorm


class TransformerBlock(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.attention = MultiHeadAttention(config)
        self.norm1 = LayerNorm(config.embedding_dim)
        self.feed_forward = FeedForward(config.embedding_dim)
        self.norm2 = LayerNorm(config.embedding_dim)

    def forward(self, x, debug=False, trace=None):
        if trace is None:
            update = self.attention(x, debug=debug)
        else:
            update, weights = self.attention(x, return_attention=True, debug=debug)
            trace.update(embedding=x[0, -1].tolist(), attention=update[0, -1].tolist(),
                         heads=weights[0, :, -1].tolist())
        residual = x + update
        x = self.norm1(residual, debug=debug)
        if trace is not None:
            row = residual[0, -1]
            trace.update(residual=row.tolist(), mean=row.mean().item(),
                         variance=row.var(unbiased=False).item(), epsilon=self.norm1.epsilon,
                         gamma=self.norm1.gamma.tolist(), beta=self.norm1.beta.tolist(),
                         normalized=x[0, -1].tolist())
        feed = self.feed_forward(x)
        residual = x + feed
        output = self.norm2(residual, debug=debug)
        if trace is not None:
            trace.update(feed=feed[0, -1].tolist(), second=residual[0, -1].tolist(),
                         output=output[0, -1].tolist())
        return output


class LanguageModel(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.embeddings = EmbeddingLayer(config)
        self.blocks = nn.ModuleList(TransformerBlock(config)
                                    for _ in range(config.num_layers))
        self.readout = nn.Linear(config.embedding_dim, config.vocab_size)

    def forward(self, tokens, debug=False, trace=None):
        x = self.embeddings(tokens)
        if trace is not None:
            trace.update(token=self.embeddings.token_embedding.weight[tokens[0, -1]].tolist(),
                         position=self.embeddings.position_embedding.weight[tokens.size(1)-1].tolist(),
                         blocks=[])
        for block in self.blocks:
            details = {} if trace is not None else None
            x = block(x, debug=debug, trace=details)
            if trace is not None:
                trace['blocks'].append(details)
        # Each position predicts the next character. Cross entropy expects
        # raw scores (logits), so we only use softmax when generating.
        return self.readout(x)
