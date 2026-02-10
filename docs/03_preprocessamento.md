# Pré-processamento de Dados

## 📋 Sumário

1. [Pipeline Completo](#pipeline-completo)
2. [Etapa 1: Leitura de Dados](#etapa-1-leitura-de-dados)
3. [Etapa 2: Normalização](#etapa-2-normalização)
4. [Etapa 3: Janelamento](#etapa-3-janelamento)
5. [Etapa 4: Conversão de Formato](#etapa-4-conversão-de-formato)
6. [Etapa 5: Split Train/Val/Test](#etapa-5-split-trainvaltest)
7. [Scripts de Pré-processamento](#scripts-de-pré-processamento)

---

## Pipeline Completo

### Fluxograma

```
CSV (x, y, z, label)
    ↓
[1. Leitura]
    ↓
[2. Normalização Z-score]
    ↓
[3. Janelamento]
    ↓
[4. Conversão Formato]
    ↓
[5. Split Train/Val/Test]
    ↓
Arquivos .pt (TFC) ou .npy (SimCLR)
```

### Visão Geral

O pré-processamento converte dados brutos (CSV) em formato adequado para treinamento:

1. **Leitura**: Carregar CSV com colunas x, y, z, label
2. **Normalização**: Aplicar Z-score por canal
3. **Janelamento**: Criar janelas temporais (ver [Estratégias de Janelamento](04_janelamento.md))
4. **Conversão**: Converter para formato do modelo (TFC, SimCLR, PatchTST)
5. **Split**: Dividir em train/val/test

---

## Etapa 1: Leitura de Dados

### Formato de Entrada

**CSV esperado**:
```csv
x,y,z,label
0.123,0.456,0.789,0
0.124,0.457,0.790,0
0.125,0.458,0.791,1
...
```

### Código

```python
import pandas as pd
import numpy as np

def load_csv_data(csv_path):
    """
    Carrega dados de CSV.

    Args:
        csv_path: caminho para arquivo CSV

    Returns:
        data: (N, 3) - valores x, y, z
        labels: (N,) - labels correspondentes
    """
    df = pd.read_csv(csv_path)

    # Verificar colunas necessárias
    required_cols = ['x', 'y', 'z']
    if not all(col in df.columns for col in required_cols):
        raise ValueError(f"CSV deve conter colunas: {required_cols}")

    # Extrair dados
    data = df[['x', 'y', 'z']].values  # (N, 3)

    # Extrair labels (se existirem)
    if 'label' in df.columns:
        labels = df['label'].values  # (N,)
        has_labels = True
    else:
        print("Aviso: Coluna 'label' não encontrada. Usando labels dummy.")
        labels = np.zeros(len(data), dtype=int)
        has_labels = False

    print(f"Dados carregados: {len(data)} amostras, shape: {data.shape}")

    return data, labels, has_labels
```

### Validação

```python
# Verificar dados
print(f"Shape: {data.shape}")
print(f"Valores NaN: {np.isnan(data).sum()}")
print(f"Valores Inf: {np.isinf(data).sum()}")
print(f"Range X: [{data[:, 0].min():.3f}, {data[:, 0].max():.3f}]")
print(f"Range Y: [{data[:, 1].min():.3f}, {data[:, 1].max():.3f}]")
print(f"Range Z: [{data[:, 2].min():.3f}, {data[:, 2].max():.3f}]")
print(f"Labels únicos: {np.unique(labels)}")
```

---

## Etapa 2: Normalização

### Por que Normalizar?

- **Escalas diferentes**: Canais podem ter escalas diferentes
- **Estabilidade numérica**: Ajuda na convergência do treinamento
- **Comparabilidade**: Permite comparar canais diretamente

### Z-score Normalization

Normalização por canal: `(x - mean) / std`

```python
def normalize_zscore(data):
    """
    Aplica normalização Z-score por canal.

    Args:
        data: (N, 3) - dados não normalizados

    Returns:
        data_norm: (N, 3) - dados normalizados
    """
    data_norm = data.copy()

    for i in range(3):  # Para cada canal (X, Y, Z)
        mean = data[:, i].mean()
        std = data[:, i].std()

        if std > 1e-8:  # Evitar divisão por zero
            data_norm[:, i] = (data[:, i] - mean) / std
        else:
            print(f"Aviso: Canal {i} tem desvio padrão muito baixo, pulando normalização.")

    return data_norm
```

### Validação Pós-Normalização

```python
# Verificar normalização
for i in range(3):
    mean = data_norm[:, i].mean()
    std = data_norm[:, i].std()
    print(f"Canal {i}: mean={mean:.6f}, std={std:.6f}")
    # Esperado: mean ≈ 0, std ≈ 1
```

### Alternativas

- **Min-Max**: `(x - min) / (max - min)` → [0, 1]
- **Robust**: Usa mediana e IQR (menos sensível a outliers)
- **Por janela**: Normalizar cada janela separadamente (não recomendado para TFC)

---

## Etapa 3: Janelamento

### Escolha da Estratégia

Ver [Estratégias de Janelamento](04_janelamento.md) para detalhes.

### Código

```python
from windowing_utils import (
    create_non_overlapping_windows,
    create_overlapping_windows,
    create_pure_windows,
    create_pure_windows_threshold
)

# Escolher estratégia
window_size = 100  # 4 segundos a 25Hz

if windowing_strategy == 'non_overlap':
    windows, window_labels = create_non_overlapping_windows(
        data_norm, labels, window_size)
elif windowing_strategy == 'overlap':
    stride = int(window_size * (1 - overlap))  # overlap = 0.5 → stride = 50
    windows, window_labels = create_overlapping_windows(
        data_norm, labels, window_size, stride)
elif windowing_strategy == 'pure':
    windows, window_labels = create_pure_windows(
        data_norm, labels, window_size)
elif windowing_strategy == 'pure_threshold':
    windows, window_labels = create_pure_windows_threshold(
        data_norm, labels, window_size, purity_threshold=0.95)
```

### Validação

```python
print(f"Janelas criadas: {len(windows)}")
print(f"Shape janelas: {windows.shape}")  # (N_windows, window_size, 3)
print(f"Shape labels: {window_labels.shape}")  # (N_windows,)
print(f"Labels únicos: {np.unique(window_labels)}")
print(f"Distribuição labels: {np.bincount(window_labels)}")
```

---

## Etapa 4: Conversão de Formato

### Para TFC

```python
import torch

def convert_to_tfc_format(windows, labels):
    """
    Converte janelas para formato TFC.

    Args:
        windows: (N, T, C) - janelas criadas
        labels: (N,) - labels correspondentes

    Returns:
        dict com 'samples' e 'labels' no formato TFC
    """
    # Converter de (N, T, C) para (N, C, T)
    samples = torch.from_numpy(windows).permute(0, 2, 1).float()
    labels_tensor = torch.from_numpy(labels).long()

    return {
        'samples': samples,  # Shape: (N, 3, T)
        'labels': labels_tensor  # Shape: (N,)
    }
```

### Para SimCLR

```python
import numpy as np

def convert_to_simclr_format(windows, labels):
    """
    Converte janelas para formato SimCLR.

    Args:
        windows: (N, T, C) - janelas criadas
        labels: (N,) - labels correspondentes

    Returns:
        X: (N, T, C) - features
        y: (N,) - labels
    """
    # SimCLR mantém (N, T, C)
    X = windows.astype(np.float32)
    y = labels.astype(np.int64)

    return X, y
```

### Para PatchTST

Ver seção de patches em [Implementação PatchTST](07_patchtst_implementacao.md).

---

## Etapa 5: Split Train/Val/Test

### Estratificação

**Importante**: Usar estratificação para manter distribuição de classes.

```python
from sklearn.model_selection import train_test_split

def split_train_val_test(windows, labels, test_size=0.3, val_size=0.5, random_state=42):
    """
    Divide dados em train/val/test com estratificação.

    Args:
        windows: (N, T, C) ou (N, C, T)
        labels: (N,)
        test_size: fração para test (0.3 = 30%)
        val_size: fração do restante para val (0.5 = 50% de 70% = 35%)
        random_state: seed para reprodutibilidade

    Returns:
        X_train, X_val, X_test, y_train, y_val, y_test
    """
    # Primeiro split: train vs (val+test)
    X_train, X_temp, y_train, y_temp = train_test_split(
        windows, labels,
        test_size=test_size,
        random_state=random_state,
        stratify=labels  # Estratificação
    )

    # Segundo split: val vs test
    X_val, X_test, y_val, y_test = train_test_split(
        X_temp, y_temp,
        test_size=val_size,
        random_state=random_state,
        stratify=y_temp  # Estratificação
    )

    return X_train, X_val, X_test, y_train, y_val, y_test
```

### Proporções Típicas

- **Train**: 70% (para pré-treinamento pode ser 80-90%)
- **Val**: 15% (ou 10% se train=80%)
- **Test**: 15% (ou 10% se train=80%)

### Validação

```python
# Verificar distribuição
print("Train:")
print(f"  Amostras: {len(X_train)}")
print(f"  Distribuição: {np.bincount(y_train)}")

print("Val:")
print(f"  Amostras: {len(X_val)}")
print(f"  Distribuição: {np.bincount(y_val)}")

print("Test:")
print(f"  Amostras: {len(X_test)}")
print(f"  Distribuição: {np.bincount(y_test)}")
```

---

## Scripts de Pré-processamento

### Script TFC

**Arquivo**: `TFC-pretraining/data_processing/preprocess_actbecalf_tfc.py`

**Uso**:
```bash
python preprocess_actbecalf_tfc.py \
    --csv_path data/actbecalf.csv \
    --output_dir ../../datasets/ActBeCalf \
    --window_size 100 \
    --strategy pure \
    --overlap 0.5
```

**Parâmetros**:
- `--csv_path`: Caminho para CSV
- `--output_dir`: Diretório de saída
- `--window_size`: Tamanho da janela (padrão: 100)
- `--strategy`: `non_overlap`, `overlap`, `pure`, `pure_threshold`
- `--overlap`: Fração de overlap (0.5 = 50%)
- `--purity_threshold`: Threshold de pureza (0.95 = 95%)
- `--no_normalize`: Desabilitar normalização

### Script SimCLR

**Arquivo**: `TFC-pretraining/data_processing/preprocess_actbecalf_simclr.py`

**Uso**:
```bash
python preprocess_actbecalf_simclr.py \
    --csv_path data/actbecalf.csv \
    --output_dir datasets/ActBeCalf_simclr \
    --window_size 100 \
    --strategy overlap
```

### Script PatchTST

**Arquivo**: `TFC-pretraining/data_processing/preprocess_actbecalf_patchtst.py`

**Uso**:
```bash
# Primeiro: processar para TFC
python preprocess_actbecalf_tfc.py --csv_path ... --output_dir datasets/ActBeCalf

# Depois: converter para patches
python preprocess_actbecalf_patchtst.py \
    --input_dir datasets/ActBeCalf \
    --output_dir datasets/ActBeCalf_patchtst \
    --patch_len 12 \
    --stride 12
```

---

## Pipeline Completo (Exemplo)

```python
import pandas as pd
import numpy as np
import torch
from sklearn.model_selection import train_test_split
from windowing_utils import create_pure_windows

# 1. Leitura
df = pd.read_csv('data.csv')
data = df[['x', 'y', 'z']].values
labels = df['label'].values

# 2. Normalização
for i in range(3):
    mean = data[:, i].mean()
    std = data[:, i].std()
    if std > 1e-8:
        data[:, i] = (data[:, i] - mean) / std

# 3. Janelamento
windows, window_labels = create_pure_windows(
    data, labels, window_size=100
)

# 4. Split
X_train, X_temp, y_train, y_temp = train_test_split(
    windows, window_labels, test_size=0.3, random_state=42, stratify=window_labels
)
X_val, X_test, y_val, y_test = train_test_split(
    X_temp, y_temp, test_size=0.5, random_state=42, stratify=y_temp
)

# 5. Conversão TFC
train_dict = {
    'samples': torch.from_numpy(X_train).permute(0, 2, 1).float(),
    'labels': torch.from_numpy(y_train).long()
}
val_dict = {
    'samples': torch.from_numpy(X_val).permute(0, 2, 1).float(),
    'labels': torch.from_numpy(y_val).long()
}
test_dict = {
    'samples': torch.from_numpy(X_test).permute(0, 2, 1).float(),
    'labels': torch.from_numpy(y_test).long()
}

# 6. Salvar
torch.save(train_dict, 'train.pt')
torch.save(val_dict, 'val.pt')
torch.save(test_dict, 'test.pt')
```

---

## Checklist de Validação

Antes de usar os dados processados, verifique:

- [ ] **Shape correto**: TFC `(N, C, T)`, SimCLR `(N, T, C)`
- [ ] **Normalização**: Mean ≈ 0, Std ≈ 1 por canal
- [ ] **Labels válidos**: 0 a num_classes-1, consecutivos
- [ ] **Split balanceado**: Distribuição similar em train/val/test
- [ ] **Sem NaN/Inf**: Verificar ausência de valores inválidos
- [ ] **Número de amostras**: Suficiente para treinamento

---

## Próximos Passos

- 📖 [Estratégias de Janelamento](04_janelamento.md) - Detalhes sobre janelamento
- 📖 [Adaptação para Novo Dataset](08_adaptacao_dataset.md) - Guia completo
- 📖 [Configurações](09_configuracoes.md) - Ajustar parâmetros

---

[← Voltar ao Índice](README.md) | [Anterior: Formato de Dados](02_formato_dados.md) | [Próximo: Janelamento →](04_janelamento.md)
