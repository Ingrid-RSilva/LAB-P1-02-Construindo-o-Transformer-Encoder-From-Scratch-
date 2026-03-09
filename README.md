# Laboratório P1-02 – Transformer Encoder "From Scratch"

**Disciplina:** Tópicos avançados em Inteligência Artificial
**Professor:** Prof. Dimmy Magalhães  
**Instituição:** iCEV - Instituto de Ensino Superior

---

## Descrição

Implementação do **Forward Pass** de um Encoder Transformer completo com N=6 camadas,
baseado no artigo _"Attention Is All You Need"_ (Vaswani et al., 2017).

A entrada é a frase `["Ele", "fortalece", "o", "cansado"]` e a saída é o vetor Z —
a representação contínua densa de cada token após passar pelas 6 camadas do Encoder.

> Ferramentas utilizadas: `Python 3.x`, `numpy`, `pandas`.

---

## Como rodar

**1. Instalar dependências:**

```bash
pip install numpy pandas
```

**2. Executar:**

```bash
python transformer_encoder.py
```

---

## Estrutura do código

### Passo 1 – Preparação dos Dados

- Vocabulário de 14 palavras criado como DataFrame pandas
- Frase de entrada convertida em lista de IDs inteiros
- Tabela de Embeddings simulada com `np.random.randn(vocab_size, d_model)`
- Tensor de entrada `X` com shape `(1, 4, 64)` → (BatchSize, SeqLen, d_model)

### Passo 2 – Motor Matemático

**2.1 Scaled Dot-Product Attention:**

```
Attention(Q, K, V) = softmax( Q Kᵀ / sqrt(d_k) ) V
```

- Softmax própria, numericamente estável (subtrai o máximo antes do `exp`)
- Projeções Q, K, V via multiplicação de matrizes (`X @ W`)

**2.2 Conexões Residuais + LayerNorm:**

```
Output = LayerNorm(x + Sublayer(x))
```

- Normalização no último eixo (features), com `eps=1e-6`

**2.3 Feed-Forward Network:**

```
FFN(x) = max(0, x W1 + b1) W2 + b2
```

- Expansão `d_model=64 → d_ff=256` com ReLU, contração de volta para `d_model=64`

### Passo 3 – Encoder Stack (N=6)

Fluxo executado em cada uma das 6 camadas:

```
1. X_att   = SelfAttention(X)
2. X_norm1 = LayerNorm(X + X_att)
3. X_ffn   = FFN(X_norm1)
4. X_out   = LayerNorm(X_norm1 + X_ffn)
5. X       = X_out  →  vira input da próxima camada
```

Validação de sanidade: shape `(1, 4, 64)` preservado da entrada até a saída da camada 6.

---

## Parâmetros

| Parâmetro | Valor usado | Valor original (paper) |
| --------- | ----------- | ---------------------- |
| `d_model` | 64          | 512                    |
| `d_ff`    | 256         | 2048                   |
| `N`       | 6           | 6                      |
| `seq_len` | 4           | variável               |

---

## Saída esperada

```
=== Vocabulário ===
...

Frase : ['Ele', 'fortalece', 'o', 'cansado']
IDs   : [0, 1, 2, 3]

=== Forward Pass - Encoder Stack ===
  Camada 1 -> shape: (1, 4, 64)
  ...
  Camada 6 -> shape: (1, 4, 64)

✓ Dimensões preservadas corretamente ao longo das 6 camadas.

============================================================
SAÍDA FINAL: Representação Contínua Densa Z
============================================================
  Token [0] 'Ele':
  Z = [ 1.04  0.63  -1.62 ...]

  Token [1] 'fortalece':
  Z = [ ... ]
  ...
```

---

## Nota de crédito

Claude (Anthropic) foi consultado para tirar dúvidas de sintaxe NumPy (broadcasting, `np.transpose`, `keepdims`). README criado pelo Claude, revisado por Ingrid.

