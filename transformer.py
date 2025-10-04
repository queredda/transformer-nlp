import numpy as np
from typing import Optional


def create_causal_mask(seq_len: int) -> np.ndarray:
    mask = np.tril(np.ones((seq_len, seq_len)))
    return np.where(mask == 0, -1e9, 0.0)


def softmax(x: np.ndarray) -> np.ndarray:
    exp_x = np.exp(x - np.max(x, axis=-1, keepdims=True))
    return exp_x / np.sum(exp_x, axis=-1, keepdims=True)


# Embedding Layers

class TokenEmbedding:
    def __init__(self, vocab_size: int, d_model: int):
        self.vocab_size = vocab_size
        self.d_model = d_model
        self.embedding_matrix = np.random.randn(vocab_size, d_model) * 0.02

    def forward(self, token_ids: np.ndarray) -> np.ndarray:
        return self.embedding_matrix[token_ids]


class PositionalEncoding:
    def __init__(self, d_model: int, max_seq_len: int = 512):
        self.d_model = d_model
        self.max_seq_len = max_seq_len
        self.pos_encoding = self._create_sinusoidal_encoding()

    def _create_sinusoidal_encoding(self) -> np.ndarray:
        pos_encoding = np.zeros((self.max_seq_len, self.d_model))
        position = np.arange(self.max_seq_len)[:, np.newaxis]
        div_term = np.exp(np.arange(0, self.d_model, 2) *
                         -(np.log(10000.0) / self.d_model))

        pos_encoding[:, 0::2] = np.sin(position * div_term)
        pos_encoding[:, 1::2] = np.cos(position * div_term)
        return pos_encoding

    def forward(self, x: np.ndarray) -> np.ndarray:
        seq_len = x.shape[1]
        return x + self.pos_encoding[:seq_len, :]


# Attention Mechanism

class ScaledDotProductAttention:
    def __init__(self):
        self.attention_weights = None

    def forward(self, Q: np.ndarray, K: np.ndarray, V: np.ndarray,
                mask: Optional[np.ndarray] = None) -> np.ndarray:
        d_k = Q.shape[-1]
        attention_scores = np.matmul(Q, K.swapaxes(-2, -1)) / np.sqrt(d_k)

        if mask is not None:
            attention_scores = attention_scores + mask

        attention_weights = softmax(attention_scores)
        self.attention_weights = attention_weights

        output = np.matmul(attention_weights, V)
        return output


class MultiHeadAttention:
    def __init__(self, d_model: int, num_heads: int):
        assert d_model % num_heads == 0, "d_model must be divisible by num_heads"

        self.d_model = d_model
        self.num_heads = num_heads
        self.d_k = d_model // num_heads

        self.W_Q = np.random.randn(d_model, d_model) * 0.02
        self.W_K = np.random.randn(d_model, d_model) * 0.02
        self.W_V = np.random.randn(d_model, d_model) * 0.02
        self.W_O = np.random.randn(d_model, d_model) * 0.02

        self.attention = ScaledDotProductAttention()

    def forward(self, x: np.ndarray, mask: Optional[np.ndarray] = None) -> np.ndarray:
        batch_size, seq_len, d_model = x.shape

        Q = np.matmul(x, self.W_Q)
        K = np.matmul(x, self.W_K)
        V = np.matmul(x, self.W_V)

        Q = self._split_heads(Q, batch_size)
        K = self._split_heads(K, batch_size)
        V = self._split_heads(V, batch_size)

        attention_output = self.attention.forward(Q, K, V, mask)
        attention_output = self._combine_heads(attention_output, batch_size)

        output = np.matmul(attention_output, self.W_O)
        return output

    def _split_heads(self, x: np.ndarray, batch_size: int) -> np.ndarray:
        seq_len = x.shape[1]
        x = x.reshape(batch_size, seq_len, self.num_heads, self.d_k)
        return x.transpose(0, 2, 1, 3)

    def _combine_heads(self, x: np.ndarray, batch_size: int) -> np.ndarray:
        seq_len = x.shape[2]
        x = x.transpose(0, 2, 1, 3)
        return x.reshape(batch_size, seq_len, self.d_model)


# Feed-Forward Network

class FeedForwardNetwork:
    def __init__(self, d_model: int, d_ff: int, activation: str = 'relu'):
        self.d_model = d_model
        self.d_ff = d_ff
        self.activation = activation

        self.W1 = np.random.randn(d_model, d_ff) * 0.02
        self.b1 = np.zeros(d_ff)
        self.W2 = np.random.randn(d_ff, d_model) * 0.02
        self.b2 = np.zeros(d_model)

    def forward(self, x: np.ndarray) -> np.ndarray:
        hidden = np.matmul(x, self.W1) + self.b1

        if self.activation == 'relu':
            hidden = np.maximum(0, hidden)
        elif self.activation == 'gelu':
            hidden = 0.5 * hidden * (1 + np.tanh(np.sqrt(2 / np.pi) * (hidden + 0.044715 * hidden**3)))
        else:
            raise ValueError(f"Unknown activation: {self.activation}")

        output = np.matmul(hidden, self.W2) + self.b2
        return output


# Normalization

class LayerNorm:
    def __init__(self, d_model: int, eps: float = 1e-6):
        self.d_model = d_model
        self.eps = eps
        self.gamma = np.ones(d_model)
        self.beta = np.zeros(d_model)

    def forward(self, x: np.ndarray) -> np.ndarray:
        mean = np.mean(x, axis=-1, keepdims=True)
        variance = np.var(x, axis=-1, keepdims=True)
        x_normalized = (x - mean) / np.sqrt(variance + self.eps)
        return self.gamma * x_normalized + self.beta


# Transformer Block

class TransformerBlock:
    def __init__(self, d_model: int, num_heads: int, d_ff: int, activation: str = 'relu'):
        self.d_model = d_model
        self.ln1 = LayerNorm(d_model)
        self.attention = MultiHeadAttention(d_model, num_heads)
        self.ln2 = LayerNorm(d_model)
        self.ffn = FeedForwardNetwork(d_model, d_ff, activation)

    def forward(self, x: np.ndarray, mask: Optional[np.ndarray] = None) -> np.ndarray:
        # Pre-norm + attention + residual
        normalized = self.ln1.forward(x)
        attention_output = self.attention.forward(normalized, mask)
        x = x + attention_output

        # Pre-norm + FFN + residual
        normalized = self.ln2.forward(x)
        ffn_output = self.ffn.forward(normalized)
        x = x + ffn_output

        return x


# GPT Model

class GPTModel:
    def __init__(self,
                 vocab_size: int,
                 d_model: int = 256,
                 num_layers: int = 4,
                 num_heads: int = 8,
                 d_ff: int = 1024,
                 max_seq_len: int = 512,
                 activation: str = 'gelu',
                 weight_tying: bool = True):

        self.vocab_size = vocab_size
        self.d_model = d_model
        self.num_layers = num_layers
        self.weight_tying = weight_tying

        self.token_embedding = TokenEmbedding(vocab_size, d_model)
        self.pos_encoding = PositionalEncoding(d_model, max_seq_len)

        self.blocks = [
            TransformerBlock(d_model, num_heads, d_ff, activation)
            for _ in range(num_layers)
        ]

        self.ln_f = LayerNorm(d_model)

        if weight_tying:
            self.output_projection = self.token_embedding.embedding_matrix.T
        else:
            self.output_projection = np.random.randn(d_model, vocab_size) * 0.02

    def forward(self, token_ids: np.ndarray, return_attention: bool = False) -> dict:
        batch_size, seq_len = token_ids.shape
        mask = create_causal_mask(seq_len)

        x = self.token_embedding.forward(token_ids)
        x = self.pos_encoding.forward(x)

        attention_weights = []
        for i, block in enumerate(self.blocks):
            x = block.forward(x, mask)
            if return_attention:
                attention_weights.append(block.attention.attention.attention_weights)

        x = self.ln_f.forward(x)
        logits = np.matmul(x, self.output_projection)

        last_logits = logits[:, -1, :]
        next_token_probs = softmax(last_logits)

        outputs = {
            'logits': logits,
            'next_token_probs': next_token_probs
        }

        if return_attention:
            outputs['attention_weights'] = attention_weights

        return outputs

    def generate(self, token_ids: np.ndarray, max_new_tokens: int = 10,
                 temperature: float = 1.0) -> np.ndarray:
        generated = token_ids.copy()

        for _ in range(max_new_tokens):
            outputs = self.forward(generated)
            next_token_probs = outputs['next_token_probs']

            next_token_probs = next_token_probs ** (1.0 / temperature)
            next_token_probs = next_token_probs / np.sum(next_token_probs, axis=-1, keepdims=True)

            next_token = np.argmax(next_token_probs, axis=-1, keepdims=True)
            generated = np.concatenate([generated, next_token], axis=1)

        return generated


# Utilities

def count_parameters(model: GPTModel) -> int:
    total = 0

    total += model.token_embedding.embedding_matrix.size

    for block in model.blocks:
        total += block.attention.W_Q.size
        total += block.attention.W_K.size
        total += block.attention.W_V.size
        total += block.attention.W_O.size

        total += block.ffn.W1.size
        total += block.ffn.b1.size
        total += block.ffn.W2.size
        total += block.ffn.b2.size

        total += block.ln1.gamma.size
        total += block.ln1.beta.size
        total += block.ln2.gamma.size
        total += block.ln2.beta.size

    total += model.ln_f.gamma.size
    total += model.ln_f.beta.size

    if not model.weight_tying:
        total += model.output_projection.size

    return total


def test_transformer():
    print("Testing Transformer Implementation\n")

    model = GPTModel(
        vocab_size=100,
        d_model=256,
        num_layers=2,
        num_heads=8,
        d_ff=1024,
        max_seq_len=64,
        activation='gelu'
    )

    token_ids = np.array([[1, 2, 3, 4, 5], [6, 7, 8, 9, 10]])
    print(f"Input tokens: {token_ids}")
    print(f"Input shape: {token_ids.shape}\n")

    outputs = model.forward(token_ids, return_attention=True)

    logits = outputs['logits']
    next_token_probs = outputs['next_token_probs']
    attention_weights = outputs['attention_weights']

    print(f"Logits shape: {logits.shape}")
    print(f"Next token probabilities shape: {next_token_probs.shape}")
    print(f"Probability sum: {np.sum(next_token_probs, axis=-1)}")
    print(f"All probabilities non-negative: {np.all(next_token_probs >= 0)}")

    print("\nCausal Masking Verification")
    first_attn = attention_weights[0][0, 0, :, :]
    upper_triangle = np.triu(first_attn, k=1)
    print(f"Upper triangle sum (should be ~0): {np.sum(upper_triangle):.10f}")

    row_sums = np.sum(first_attn, axis=-1)
    print(f"Attention row sums (should be all 1.0): {row_sums}")

    print(f"\nTotal parameters: {count_parameters(model):,}")

    return model, outputs


if __name__ == "__main__":
    test_transformer()
