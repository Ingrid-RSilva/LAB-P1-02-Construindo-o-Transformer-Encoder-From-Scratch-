import numpy as np
import pandas as pd

np.random.seed(42)

# PASSO 1: Preparação dos Dados

# 1. Vocabulário como DataFrame pandas
vocabulario = {
    "palavra": ["Ele", "fortalece", "o", "cansado", "e", "multiplica", "as", "forças", "ao", "que", "não", "tem", "nenhum", "vigor"],
    "id":      [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13]
}
df_vocab = pd.DataFrame(vocabulario)
print("=== Vocabulário ===")
print(df_vocab.to_string(index=False))

# Mapa palavra -> id para lookup rápido
word2id = dict(zip(df_vocab["palavra"], df_vocab["id"]))

# 2. Frase de entrada -> lista de IDs
frase = ["Ele", "fortalece", "o", "cansado"]
input_ids = [word2id[w] for w in frase]
print(f"\nFrase : {frase}")
print(f"IDs   : {input_ids}")

# 3. Tabela de Embeddings simulada
vocab_size = len(df_vocab)
d_model    = 64 

embedding_table = np.random.randn(vocab_size, d_model)  # (vocab_size, d_model)

# 4. Tensor de entrada X: (BatchSize, SequenceLength, d_model)
seq_len    = len(input_ids)
batch_size = 1

X = embedding_table[input_ids]          # (seq_len, d_model)
X = X[np.newaxis, :, :]                 # (1, seq_len, d_model)  -> batch dimension

print(f"\nd_model    = {d_model}")
print(f"vocab_size = {vocab_size}")
print(f"seq_len    = {seq_len}")
print(f"Shape de X (BatchSize, SeqLen, d_model) = {X.shape}")

# PASSO 2: O Motor Matemático

#2.1 Scaled Dot-Product Attention

def softmax(x):
    """Softmax numericamente estável ao longo do último eixo."""
    x_max = np.max(x, axis=-1, keepdims=True)   # subtrai o máximo p/ estabilidade
    e_x   = np.exp(x - x_max)
    return e_x / np.sum(e_x, axis=-1, keepdims=True)


def scaled_dot_product_attention(Q, K, V):
    """
    Attention(Q, K, V) = softmax(Q K^T / sqrt(d_k)) V
    Entradas: Q, K, V com shape (batch, seq, d_k) ou (batch, seq, d_v)
    """
    d_k = Q.shape[-1]

    # scores: (batch, seq, seq)
    scores  = Q @ K.transpose(0, 2, 1) / np.sqrt(d_k)
    weights = softmax(scores)           # (batch, seq, seq)
    output  = weights @ V               # (batch, seq, d_v)
    return output


# Inicializa pesos de projeção para Q, K, V
WQ = np.random.randn(d_model, d_model)
WK = np.random.randn(d_model, d_model)
WV = np.random.randn(d_model, d_model)

def self_attention(X):
    """Self-Attention usando os pesos globais WQ, WK, WV."""
    Q = X @ WQ   # (batch, seq, d_model)
    K = X @ WK
    V = X @ WV
    return scaled_dot_product_attention(Q, K, V)


#2.2 Conexões Residuais e LayerNorm

def layer_norm(x, eps=1e-6):
    """
    Normalização de camada: opera no último eixo (features).
    Fórmula: (x - mean) / sqrt(var + eps)
    """
    mean = np.mean(x, axis=-1, keepdims=True)
    var  = np.var( x, axis=-1, keepdims=True)
    return (x - mean) / np.sqrt(var + eps)


#2.3 Feed-Forward Network

# Dimensão interna do FFN
d_ff = d_model * 4  #256

# Pesos e biases das duas camadas lineares
W1 = np.random.randn(d_model, d_ff)
b1 = np.zeros(d_ff)
W2 = np.random.randn(d_ff, d_model)
b2 = np.zeros(d_model)

def feed_forward(x):
    """
    FFN(x) = max(0, x W1 + b1) W2 + b2
    Expande d_model -> d_ff (ReLU) -> d_model
    """
    hidden = np.maximum(0, x @ W1 + b1)   # ReLU: (batch, seq, d_ff)
    output = hidden @ W2 + b2             # (batch, seq, d_model)
    return output

# PASSO 3: Empilhando tudo - N = 6 camadas do Encoder

N_LAYERS = 6

print("\n=== Forward Pass - Encoder Stack ===")
print(f"Input shape : {X.shape}")

Z = X.copy()

for layer_idx in range(1, N_LAYERS + 1):
    # Cada camada tem seus próprios pesos (reinicializa para simular camadas independentes)
    WQ = np.random.randn(d_model, d_model)
    WK = np.random.randn(d_model, d_model)
    WV = np.random.randn(d_model, d_model)
    W1 = np.random.randn(d_model, d_ff)
    b1 = np.zeros(d_ff)
    W2 = np.random.randn(d_ff, d_model)
    b2 = np.zeros(d_model)

    # 1. Self-Attention
    X_att   = self_attention(Z)

    # 2. Add & LayerNorm (residual + normalização)
    X_norm1 = layer_norm(Z + X_att)

    # 3. Feed-Forward Network
    X_ffn   = feed_forward(X_norm1)

    # 4. Add & LayerNorm (residual + normalização)
    X_out   = layer_norm(X_norm1 + X_ffn)

    # 5. Output desta camada vira input da próxima
    Z = X_out

    print(f"  Camada {layer_idx} -> shape: {Z.shape}")

# Validação de Sanidade

print(f"\n=== Validação de Sanidade ===")
print(f"Shape de entrada  : {X.shape}  (BatchSize, Tokens, d_model)")
print(f"Shape de saída Z  : {Z.shape}  (BatchSize, Tokens, d_model)")

assert Z.shape == X.shape, "ERRO: shape de entrada e saída não batem!"
print("✓ Dimensões preservadas corretamente ao longo das 6 camadas.")
print("\n" + "="*60)
print("SAÍDA FINAL: Representação Contínua Densa Z")
print("="*60)
print(f"Frase de entrada : {frase}")
print(f"Shape de Z       : {Z.shape}  → (BatchSize=1, Tokens={seq_len}, d_model={d_model})")
print()
print("Cada token da frase agora é um vetor denso de dimensão 64,")
print("contextualizado após 6 camadas do Encoder:\n")

for i, palavra in enumerate(frase):
    print(f"  Token [{i}] '{palavra}':")
    print(f"  Z = {np.round(Z[0, i, :], 4)}")
    print()