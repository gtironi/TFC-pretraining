# Formato de Dados

## 📋 Sumário

1. [Formato TFC](#formato-tfc)
2. [Formato SimCLR](#formato-simclr)
3. [Formato PatchTST](#formato-patchtst)
4. [Conversões Entre Formatos](#conversões-entre-formatos)
5. [Exemplo: ActBeCalf](#exemplo-actbecalf)

---

## Formato TFC

### Formato de Arquivo

**Extensão**: `.pt` (PyTorch tensor)

### Estrutura do Arquivo

```python
{
    'samples': torch.Tensor,  # Shape: (N, C, T)
    'labels': torch.Tensor   # Shape: (N,)
}
```

Onde:
- **N**: Número de amostras (janelas)
- **C**: Número de canais (ex: 3 para X, Y, Z)
- **T**: Comprimento temporal (ex: 100 amostras = 4 segundos a 25Hz)

### Exemplo de Shape

```python
# Para ActBeCalf:
samples.shape = (10000, 3, 100)  # 10000 janelas, 3 canais, 100 timesteps
labels.shape = (10000,)          # 10000 labels
```

### Características Importantes

1. **Ordem das dimensões**: `(N, C, T)` - **Canais na segunda dimensão**
2. **Tipo de dados**: `float32` para samples, `int64` (long) para labels
3. **Normalização**: Geralmente normalizado (Z-score por canal)
4. **Labels**: Devem começar em 0 e ser consecutivos (0, 1, 2, ..., num_classes-1)

### Código de Carregamento

```python
import torch

# Carregar dataset
dataset = torch.load('train.pt')
samples = dataset['samples']  # (N, C, T)
labels = dataset['labels']    # (N,)

print(f"Samples shape: {samples.shape}")
print(f"Labels shape: {labels.shape}")
print(f"Unique labels: {torch.unique(labels)}")
```

---

## Formato SimCLR

### Formato de Arquivo

**Extensão**: `.npy` (NumPy arrays)

### Estrutura

Dois arquivos separados:
- `train_x.npy`: Features shape `(N, T, C)`
- `train_y.npy`: Labels shape `(N,)`

### Diferenças do TFC

| Aspecto | TFC | SimCLR |
|--------|-----|--------|
| **Formato** | `.pt` (dict) | `.npy` (arrays separados) |
| **Dimensões** | `(N, C, T)` | `(N, T, C)` |
| **Biblioteca** | PyTorch | NumPy |
| **Tipo** | `torch.Tensor` | `numpy.ndarray` |

### Código de Carregamento

```python
import numpy as np

# Carregar dataset
X_train = np.load('train_x.npy')  # (N, T, C)
y_train = np.load('train_y.npy')  # (N,)

print(f"X shape: {X_train.shape}")
print(f"Y shape: {y_train.shape}")
```

### Conversão TFC → SimCLR

```python
import torch
import numpy as np

# Carregar TFC
tfc_data = torch.load('train.pt')
samples = tfc_data['samples']  # (N, C, T)

# Converter para SimCLR
simclr_x = samples.permute(0, 2, 1).numpy()  # (N, T, C)
simclr_y = tfc_data['labels'].numpy()         # (N,)

# Salvar
np.save('train_x.npy', simclr_x)
np.save('train_y.npy', simclr_y)
```

---

## Formato PatchTST

### Formato de Arquivo

**Extensão**: `.pt` (PyTorch tensor)

### Estrutura do Arquivo

```python
{
    'patches': torch.Tensor,  # Shape: (N_patches, patch_len, C)
    'labels': torch.Tensor   # Shape: (N_patches,)
}
```

Onde:
- **N_patches**: Número total de patches (pode ser > N janelas)
- **patch_len**: Tamanho de cada patch (ex: 12)
- **C**: Número de canais

### Processo de Criação

1. **Janelas**: Primeiro criar janelas (como TFC)
2. **Patches**: Dividir cada janela em patches menores
3. **Padding**: Aplicar padding simétrico se necessário

### Exemplo de Shape

```python
# Para ActBeCalf com janelas de 100 e patches de 12:
# Se temos 1000 janelas de 100 timesteps:
# - Cada janela gera ~8 patches (100 // 12 = 8)
# - Total: 1000 * 8 = 8000 patches

patches.shape = (8000, 12, 3)  # 8000 patches, 12 timesteps, 3 canais
labels.shape = (8000,)          # 8000 labels (herdados das janelas)
```

### Código de Carregamento

```python
import torch

# Carregar dataset
dataset = torch.load('train_patches.pt')
patches = dataset['patches']  # (N_patches, patch_len, C)
labels = dataset['labels']    # (N_patches,)

print(f"Patches shape: {patches.shape}")
print(f"Labels shape: {labels.shape}")
```

---

## Conversões Entre Formatos

### CSV → TFC

```python
import pandas as pd
import numpy as np
import torch

# 1. Ler CSV
df = pd.read_csv('data.csv')  # Colunas: x, y, z, label
data = df[['x', 'y', 'z']].values  # (N, 3)
labels = df['label'].values        # (N,)

# 2. Criar janelas (exemplo: 100 amostras)
window_size = 100
windows = []
window_labels = []

for i in range(0, len(data) - window_size + 1, window_size):
    window = data[i:i+window_size]  # (100, 3)
    windows.append(window)
    window_labels.append(labels[i])  # Label da primeira amostra

windows = np.array(windows)  # (N_windows, 100, 3)

# 3. Converter para formato TFC: (N, C, T)
samples = torch.from_numpy(windows).permute(0, 2, 1).float()  # (N, 3, 100)
labels_tensor = torch.from_numpy(np.array(window_labels)).long()

# 4. Salvar
dataset = {'samples': samples, 'labels': labels_tensor}
torch.save(dataset, 'train.pt')
```

### TFC → SimCLR

```python
import torch
import numpy as np

# Carregar TFC
tfc_data = torch.load('train.pt')
samples = tfc_data['samples']  # (N, C, T)
labels = tfc_data['labels']    # (N,)

# Converter: (N, C, T) → (N, T, C)
simclr_x = samples.permute(0, 2, 1).numpy()
simclr_y = labels.numpy()

# Salvar
np.save('train_x.npy', simclr_x)
np.save('train_y.npy', simclr_y)
```

### TFC → PatchTST

```python
import torch
import numpy as np

# Carregar TFC
tfc_data = torch.load('train.pt')
samples = tfc_data['samples']  # (N, C, T)
labels = tfc_data['labels']    # (N,)

# Converter para (N, T, C)
windows = samples.permute(0, 2, 1).numpy()  # (N, T, C)

# Criar patches
patch_len = 12
stride = 12
all_patches = []
all_labels = []

for i, window in enumerate(windows):
    # Criar patches da janela
    patches = []
    for j in range(0, len(window) - patch_len + 1, stride):
        patch = window[j:j+patch_len]  # (patch_len, C)
        patches.append(patch)

    patches = np.array(patches)  # (num_patches, patch_len, C)
    all_patches.append(patches)
    all_labels.extend([labels[i].item()] * len(patches))

all_patches = np.concatenate(all_patches, axis=0)  # (N_patches, patch_len, C)

# Salvar
dataset = {
    'patches': torch.from_numpy(all_patches).float(),
    'labels': torch.from_numpy(np.array(all_labels)).long()
}
torch.save(dataset, 'train_patches.pt')
```

---

## Exemplo: ActBeCalf

### Dados Brutos

**Formato CSV**:
```csv
x,y,z,label
0.123,0.456,0.789,0
0.124,0.457,0.790,0
...
```

**Características**:
- Taxa de amostragem: 25 Hz
- 3 canais: X, Y, Z (acelerômetro)
- Labels: 21 comportamentos (0-20)

### Processamento para TFC

```python
# 1. Ler CSV
df = pd.read_csv('actbecalf.csv')
data = df[['x', 'y', 'z']].values  # (2467162, 3)
labels = df['label'].values        # (2467162,)

# 2. Normalizar (Z-score por canal)
for i in range(3):
    mean = data[:, i].mean()
    std = data[:, i].std()
    data[:, i] = (data[:, i] - mean) / std

# 3. Criar janelas de 100 amostras (4 segundos)
window_size = 100
# ... (usar função de janelamento)

# 4. Converter para formato TFC
samples = torch.from_numpy(windows).permute(0, 2, 1).float()  # (N, 3, 100)
labels_tensor = torch.from_numpy(window_labels).long()

# 5. Salvar
dataset = {'samples': samples, 'labels': labels_tensor}
torch.save(dataset, 'train.pt')
```

### Resultado Final

```python
# Shape esperado:
samples.shape = (24671, 3, 100)  # ~24671 janelas de 4 segundos
labels.shape = (24671,)

# Labels únicos:
unique_labels = [0, 1, 2, ..., 20]  # 21 classes
```

---

## Checklist de Validação

Antes de usar os dados, verifique:

- [ ] **Shape correto**: TFC `(N, C, T)`, SimCLR `(N, T, C)`, PatchTST `(N_patches, patch_len, C)`
- [ ] **Tipos corretos**: `float32` para features, `int64` para labels
- [ ] **Labels válidos**: Começam em 0, são consecutivos, máximo = num_classes - 1
- [ ] **Normalização**: Dados normalizados (Z-score por canal)
- [ ] **Sem NaN/Inf**: Verificar ausência de valores inválidos
- [ ] **Split correto**: Train/Val/Test separados corretamente

---

## Próximos Passos

- 📖 [Pré-processamento de Dados](03_preprocessamento.md) - Pipeline completo
- 📖 [Estratégias de Janelamento](04_janelamento.md) - Como criar janelas
- 📖 [Adaptação para Novo Dataset](08_adaptacao_dataset.md) - Guia passo-a-passo

---

[← Voltar ao Índice](README.md) | [Anterior: Visão Geral](01_visao_geral.md) | [Próximo: Pré-processamento →](03_preprocessamento.md)
