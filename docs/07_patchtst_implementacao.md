# Implementação PatchTST

## 📋 Sumário

1. [Conceito de Patches](#conceito-de-patches)
2. [Criação de Patches](#criação-de-patches)
3. [Padding Simétrico](#padding-simétrico)
4. [Arquitetura PatchTST](#arquitetura-patchtst)
5. [Integração com TFC](#integração-com-tfc)
6. [Pré-treinamento com Masking](#pré-treinamento-com-masking)

---

## Conceito de Patches

### Analogia com Vision Transformer

Assim como o ViT divide imagens em patches, o PatchTST divide séries temporais em **patches temporais**.

### Processo

```
Série Temporal: [t1, t2, t3, ..., t100]
                    ↓
Patches (patch_len=12, stride=12):
  Patch 1: [t1, t2, ..., t12]
  Patch 2: [t13, t14, ..., t24]
  ...
  Patch 8: [t89, t90, ..., t100]
```

### Vantagens

- ✅ **Eficiência**: Processa patches menores em vez de série completa
- ✅ **Escalabilidade**: Funciona bem com séries longas
- ✅ **Pré-treinamento**: Permite masking (similar a BERT)

---

## Criação de Patches

### Algoritmo Básico

```python
def create_patches(sequence, patch_len, stride):
    """
    Args:
        sequence: (T, C) - T timesteps, C canais
        patch_len: tamanho do patch (ex: 12)
        stride: passo entre patches (ex: 12)

    Returns:
        patches: (num_patches, patch_len, C)
    """
    patches = []
    i = 0
    while i + patch_len <= len(sequence):
        patch = sequence[i:i+patch_len]  # (patch_len, C)
        patches.append(patch)
        i += stride

    return np.array(patches)
```

### Exemplo

```python
# Série: 100 timesteps, 3 canais
sequence = np.random.randn(100, 3)

# Criar patches: patch_len=12, stride=12
patches = create_patches(sequence, patch_len=12, stride=12)
# Resultado: (8, 12, 3) - 8 patches de 12 timesteps cada
```

### Cálculo do Número de Patches

```python
num_patches = (T - patch_len) // stride + 1

# Exemplo:
# T = 100, patch_len = 12, stride = 12
num_patches = (100 - 12) // 12 + 1 = 8
```

---

## Padding Simétrico

### Problema

Se `(T - patch_len) % stride != 0`, a última parte da série não forma um patch completo.

### Solução: Padding Simétrico

**Método**: Replicar o último valor `k` vezes até formar número inteiro de patches.

### Algoritmo

```python
def create_patches_with_padding(sequence, patch_len, stride):
    """
    Cria patches com padding simétrico.

    Baseado no PatchTST: "symmetric padding is applied by replicating
    the last value k times such that the padded sequence accommodates
    an integer number of patches"
    """
    T, C = sequence.shape

    # Calcular número de patches sem padding
    num_patches_no_padding = (T - patch_len) // stride + 1

    # Calcular comprimento necessário
    required_length = (num_patches_no_padding - 1) * stride + patch_len

    # Calcular padding necessário
    padding_needed = max(0, required_length - T)

    # Aplicar padding (replicar último valor)
    if padding_needed > 0:
        last_value = sequence[-1:]  # (1, C)
        padding = np.repeat(last_value, padding_needed, axis=0)
        padded_sequence = np.concatenate([sequence, padding], axis=0)
    else:
        padded_sequence = sequence

    # Criar patches
    patches = []
    i = 0
    while i + patch_len <= len(padded_sequence):
        patch = padded_sequence[i:i+patch_len]
        patches.append(patch)
        i += stride

    return np.array(patches), padding_needed
```

### Exemplo

```python
# Série: 95 timesteps (não divisível por 12)
sequence = np.random.randn(95, 3)

# Sem padding: (95 - 12) // 12 + 1 = 7 patches (perde 11 timesteps)
# Com padding: adiciona 1 timestep (replica último valor)
# Resultado: 96 timesteps → 8 patches completos
```

---

## Arquitetura PatchTST

### Componentes

```
Input (T, C)
    ↓
Patches (num_patches, patch_len, C)
    ↓
Patch Embedding (num_patches, d_model)
    ↓
Transformer Encoder (num_patches, d_model)
    ↓
Head (task-specific)
```

### Patch Embedding

Cada patch é convertido em embedding vetorial:

```python
# Patch: (patch_len, C) → Embedding: (d_model,)
patch_embedding = nn.Linear(patch_len * C, d_model)
```

### Transformer Encoder

Processa sequência de patches como tokens:

```python
# Input: (batch, num_patches, d_model)
# Output: (batch, num_patches, d_model)
transformer_output = TransformerEncoder(patches_embeddings)
```

### Head

Depende da tarefa:
- **Classificação**: Flatten → Linear(num_classes)
- **Forecast**: Linear(target_window)
- **Pré-treinamento**: Reconstrução de patches mascarados

---

## Integração com TFC

### TFC_PatchTST

Substitui o encoder temporal do TFC pelo PatchTST:

```python
class TFC_PatchTST(nn.Module):
    def __init__(self, configs):
        # Encoder Temporal: PatchTST
        self.patchtst_encoder_t = PatchTSTEncoder(...)

        # Encoder Frequência: Mantém original (FFT + Transformer)
        encoder_layers_f = TransformerEncoderLayer(...)
        self.transformer_encoder_f = TransformerEncoder(encoder_layers_f, 2)

        # Projectors
        self.projector_t = nn.Sequential(...)
        self.projector_f = nn.Sequential(...)

    def forward(self, x_in_t, x_in_f):
        # Temporal: criar patches e processar
        patches = self._create_patches(x_in_t, patch_len, stride)
        h_time = self.patchtst_encoder_t(patches)
        z_time = self.projector_t(h_time)

        # Frequência: manter original
        f = self.transformer_encoder_f(x_in_f)
        h_freq = f.reshape(f.shape[0], -1)
        z_freq = self.projector_f(h_freq)

        return h_time, z_time, h_freq, z_freq
```

### Vantagens

- ✅ **Eficiência**: PatchTST é mais eficiente para séries longas
- ✅ **Dualidade**: Mantém exploração tempo-frequência do TFC
- ✅ **Escalabilidade**: Funciona bem com janelas maiores

---

## Pré-treinamento com Masking

### Conceito

Similar ao BERT: mascarar alguns patches e treinar modelo para reconstruí-los.

### Processo

```python
# 1. Criar patches
patches = create_patches(sequence, patch_len, stride)

# 2. Mascarar patches aleatórios (mask_ratio = 0.4)
masked_patches, mask = random_masking(patches, mask_ratio=0.4)

# 3. Processar com Transformer
output = transformer(masked_patches)

# 4. Reconstruir patches mascarados
reconstructed = reconstruction_head(output[mask])

# 5. Loss: MSE entre original e reconstruído
loss = MSE(patches[mask], reconstructed)
```

### Código

```python
class PatchMaskCB(Callback):
    def __init__(self, patch_len, stride, mask_ratio=0.4):
        self.patch_len = patch_len
        self.stride = stride
        self.mask_ratio = mask_ratio

    def random_masking(self, xb):
        # xb: (batch, num_patches, n_vars, patch_len)
        num_patches = xb.shape[1]
        num_masked = int(num_patches * self.mask_ratio)

        # Selecionar patches aleatórios para mascarar
        mask_indices = torch.randperm(num_patches)[:num_masked]
        mask = torch.zeros(num_patches, dtype=torch.bool)
        mask[mask_indices] = True

        # Mascarar (substituir por zeros ou learnable token)
        xb_masked = xb.clone()
        xb_masked[:, mask] = 0  # ou learnable mask token

        return xb_masked, mask
```

---

## Parâmetros Importantes

### Patch Length e Stride

```python
# Para ActBeCalf (janela de 100 timesteps):
patch_len = 12
stride = 12
num_patches = (100 - 12) // 12 + 1 = 8

# Overlap entre patches:
# stride < patch_len → overlap
# stride = patch_len → sem overlap (padrão)
```

### Arquitetura

```python
n_layers = 3          # Camadas do Transformer
n_heads = 16          # Attention heads
d_model = 128         # Dimensão do embedding
d_ff = 512            # Dimensão do feedforward
dropout = 0.2         # Dropout
```

### Masking

```python
mask_ratio = 0.4      # 40% dos patches mascarados
```

---

## Pré-processamento para PatchTST

### Script

```bash
# 1. Primeiro: processar para TFC (criar janelas)
python preprocess_actbecalf_tfc.py \
    --csv_path data/actbecalf.csv \
    --output_dir datasets/ActBeCalf \
    --window_size 100

# 2. Depois: converter para patches
python preprocess_actbecalf_patchtst.py \
    --input_dir datasets/ActBeCalf \
    --output_dir datasets/ActBeCalf_patchtst \
    --patch_len 12 \
    --stride 12
```

### Formato de Saída

```python
{
    'patches': torch.Tensor,  # (N_patches, patch_len, C)
    'labels': torch.Tensor   # (N_patches,)
}
```

---

## Próximos Passos

- 📖 [Implementação TFC](05_tfc_implementacao.md) - Entender TFC original
- 📖 [Treinamento](10_treinamento.md) - Como treinar PatchTST
- 📖 [Adaptação para Novo Dataset](08_adaptacao_dataset.md) - Adaptar para seu dataset

---

[← Voltar ao Índice](README.md) | [Anterior: SimCLR](06_simclr_implementacao.md) | [Próximo: Adaptação →](08_adaptacao_dataset.md)
