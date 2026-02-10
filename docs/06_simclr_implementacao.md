# Implementação SimCLR

## 📋 Sumário

1. [Arquitetura](#arquitetura)
2. [Base Model](#base-model)
3. [Projection Head](#projection-head)
4. [Augmentations](#augmentations)
5. [Loss Function](#loss-function)
6. [Treinamento](#treinamento)
7. [Diferenças do TFC](#diferenças-do-tfc)

---

## Arquitetura

### Visão Geral

SimCLR usa um encoder base seguido de um projection head:

```
Input ──> Augmentation 1 ──> Base Encoder ──> Projection Head ──> z1
                                                                    │
                                                                    ├──> NT-Xent Loss
                                                                    │
Input ──> Augmentation 2 ──> Base Encoder ──> Projection Head ──> z2
```

### Características

- **Apenas domínio temporal** (não usa frequência)
- **CNN 1D** como encoder base (não Transformer)
- **Múltiplas augmentações** (jitter, scaling, rotation, etc.)
- **NT-Xent Loss** (mesma do TFC)

---

## Base Model

### Arquitetura CNN 1D

```python
def create_base_model(input_shape, model_name="base_model"):
    """
    Args:
        input_shape: (window_size, num_channels) - ex: (1500, 1)

    Returns:
        model: tf.keras.Model
    """
    inputs = tf.keras.Input(shape=input_shape)

    # Conv1D: 32 filters, kernel=24
    x = tf.keras.layers.Conv1D(32, 24, activation='relu',
                                kernel_regularizer=tf.keras.regularizers.l2(1e-4))(inputs)
    x = tf.keras.layers.Dropout(0.1)(x)

    # Conv1D: 64 filters, kernel=16
    x = tf.keras.layers.Conv1D(64, 16, activation='relu',
                                kernel_regularizer=tf.keras.regularizers.l2(1e-4))(x)
    x = tf.keras.layers.Dropout(0.1)(x)

    # Conv1D: 96 filters, kernel=8
    x = tf.keras.layers.Conv1D(96, 8, activation='relu',
                                kernel_regularizer=tf.keras.regularizers.l2(1e-4))(x)
    x = tf.keras.layers.Dropout(0.1)(x)

    # Global Max Pooling
    x = tf.keras.layers.GlobalMaxPool1D()(x)

    return tf.keras.Model(inputs, x, name=model_name)
```

### Características

- **3 camadas convolucionais**: 32 → 64 → 96 filtros
- **Kernels decrescentes**: 24 → 16 → 8
- **Dropout**: 10% após cada camada
- **L2 regularization**: 1e-4
- **Global Max Pooling**: Reduz dimensão temporal

---

## Projection Head

### Arquitetura

```python
def attach_simclr_head(base_model, hidden_1=256, hidden_2=128, hidden_3=50):
    """
    Adiciona projection head ao base model.

    Architecture:
        base_model output
        -> Dense(256) -> ReLU
        -> Dense(128) -> ReLU
        -> Dense(50)  -> Output
    """
    input = base_model.input
    x = base_model.output

    projection_1 = tf.keras.layers.Dense(hidden_1)(x)
    projection_1 = tf.keras.layers.Activation("relu")(projection_1)

    projection_2 = tf.keras.layers.Dense(hidden_2)(projection_1)
    projection_2 = tf.keras.layers.Activation("relu")(projection_2)

    projection_3 = tf.keras.layers.Dense(hidden_3)(projection_2)

    simclr_model = tf.keras.Model(input, projection_3, name=base_model.name + "_simclr")
    return simclr_model
```

### Dimensões

- **Input**: Features do base model (96 após GlobalMaxPool)
- **Hidden 1**: 256
- **Hidden 2**: 128
- **Output**: 50 (dimensão final da representação)

---

## Augmentations

### Transformações Disponíveis

1. **Jitter**: Adicionar ruído gaussiano
2. **Scaling**: Multiplicar por fator aleatório
3. **Rotation**: Rotacionar no espaço 3D (para acelerômetro)
4. **Negation**: Inverter sinal
5. **Time Flip**: Inverter ordem temporal
6. **Permutation**: Permutar segmentos
7. **Time Warp**: Deformar temporalmente
8. **Channel Shuffle**: Embaralhar canais

### Código

```python
# Exemplo: Jitter
def jitter(x, sigma=0.8):
    return x + np.random.normal(loc=0., scale=sigma, size=x.shape)

# Exemplo: Scaling
def scaling(x, sigma=1.1):
    factor = np.random.normal(loc=2., scale=sigma, size=(x.shape[0], x.shape[2]))
    # Aplicar fator por canal
    return x * factor[:, None, :]

# Exemplo: Rotation (para acelerômetro 3D)
def rotation(x):
    # Gerar matriz de rotação aleatória 3x3
    R = scipy.stats.special_ortho_group.rvs(3)
    return np.dot(x, R)
```

### Uso

```python
# Gerar função de transformação composta
transform_funcs = [
    transformations.scaling_transform_vectorized,
    transformations.negate_transform_vectorized
]
transformation_function = simclr_utitlities.generate_composite_transform_function_simple(transform_funcs)
```

---

## Loss Function

### NT-Xent Loss

Mesma função usada no TFC (ver [Implementação TFC](05_tfc_implementacao.md#loss-functions)).

**Processo**:
1. Concatenar `[z1, z2]` → `(2*N, 50)`
2. Calcular similarity matrix
3. Positives: pares (original, augmented)
4. Negatives: todos os outros pares
5. Cross-entropy loss

**Parâmetros**:
- `temperature = 0.1` (geralmente menor que TFC)
- `batch_size`: Importante ser grande (256+)

---

## Treinamento

### Processo

```python
# 1. Criar modelo
base_model = simclr_models.create_base_model(input_shape)
simclr_model = simclr_models.attach_simclr_head(base_model)

# 2. Definir optimizer
optimizer = tf.keras.optimizers.SGD(lr_decayed_fn)

# 3. Treinar
trained_model = simclr_utitlities.simclr_train_model(
    simclr_model,
    X_train,
    optimizer,
    batch_size=256,
    transformation_function=transformation_function,
    temperature=0.1,
    epochs=5
)
```

### Fine-tuning

```python
# Criar classificador linear
linear_model = simclr_models.create_linear_model_from_base_model(
    base_model,
    output_shape=num_classes,
    intermediate_layer=7  # Após GlobalMaxPool
)

# Treinar
linear_model.fit(X_train, y_train, ...)
```

---

## Diferenças do TFC

| Aspecto | TFC | SimCLR |
|---------|-----|--------|
| **Encoder** | Transformer | CNN 1D |
| **Domínios** | Tempo + Frequência | Apenas Tempo |
| **Augmentations** | Simples (jitter) | Múltiplas |
| **Framework** | PyTorch | TensorFlow |
| **Formato Dados** | `(N, C, T)` | `(N, T, C)` |
| **Complexidade** | Média | Baixa |
| **Batch Size** | 128 | 256+ |

---

## Adaptação para ActBeCalf

### Pré-processamento

```bash
python preprocess_actbecalf_simclr.py \
    --csv_path data/actbecalf.csv \
    --output_dir datasets/ActBeCalf_simclr \
    --window_size 100 \
    --strategy overlap
```

### Formato de Saída

```
datasets/ActBeCalf_simclr/
  - train_x.npy  # (N, 100, 3)
  - train_y.npy  # (N,)
  - val_x.npy
  - val_y.npy
  - test_x.npy
  - test_y.npy
```

---

## Próximos Passos

- 📖 [Formato de Dados](02_formato_dados.md) - Diferenças de formato
- 📖 [Treinamento](10_treinamento.md) - Como treinar SimCLR
- 📖 [Implementação TFC](05_tfc_implementacao.md) - Comparação detalhada

---

[← Voltar ao Índice](README.md) | [Anterior: TFC](05_tfc_implementacao.md) | [Próximo: PatchTST →](07_patchtst_implementacao.md)
