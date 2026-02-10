# Adaptação para Novo Dataset

## 📋 Sumário

1. [Visão Geral](#visão-geral)
2. [Passo 1: Preparar Dados Brutos](#passo-1-preparar-dados-brutos)
3. [Passo 2: Pré-processar para TFC](#passo-2-pré-processar-para-tfc)
4. [Passo 3: Criar Configuração](#passo-3-criar-configuração)
5. [Passo 4: Validar Dados](#passo-4-validar-dados)
6. [Passo 5: Treinar](#passo-5-treinar)
7. [Exemplo Completo: ActBeCalf](#exemplo-completo-actbecalf)

---

## Visão Geral

Este guia mostra como adaptar o TFC para um novo dataset, usando **ActBeCalf** como exemplo.

### Pipeline Completo

```
1. CSV (x, y, z, label)
   ↓
2. Pré-processamento (normalização + janelamento)
   ↓
3. Formato TFC (.pt)
   ↓
4. Configuração (ActBeCalf_Configs.py)
   ↓
5. Treinamento
```

---

## Passo 1: Preparar Dados Brutos

### Formato Esperado

**CSV com colunas**: `x`, `y`, `z`, `label`

```csv
x,y,z,label
0.123,0.456,0.789,0
0.124,0.457,0.790,0
0.125,0.458,0.791,1
...
```

### Características do Dataset

- **Taxa de amostragem**: 25 Hz (ActBeCalf)
- **Canais**: 3 (X, Y, Z - acelerômetro)
- **Labels**: 21 comportamentos (0-20)
- **Dados brutos**: 2.467.162 amostras (~27.4 horas)

### Validação Inicial

```python
import pandas as pd

df = pd.read_csv('data/actbecalf.csv')
print(f"Shape: {df.shape}")
print(f"Colunas: {df.columns.tolist()}")
print(f"Labels únicos: {sorted(df['label'].unique())}")
print(f"Valores NaN: {df.isna().sum().sum()}")
```

---

## Passo 2: Pré-processar para TFC

### Usar Script de Pré-processamento

```bash
python TFC-pretraining/data_processing/preprocess_actbecalf_tfc.py \
    --csv_path data/actbecalf.csv \
    --output_dir datasets/ActBeCalf \
    --window_size 100 \
    --strategy pure \
    --overlap 0.5
```

### Parâmetros Importantes

- **window_size**: 100 amostras = 4 segundos a 25Hz
- **strategy**:
  - `pure`: Pureza 100% (recomendado para fine-tuning)
  - `overlap`: Overlap 50% (recomendado para pré-treinamento)
  - `non_overlap`: Sem overlap
  - `pure_threshold`: Pureza 95%

### Resultado Esperado

```
Arquivos criados:
- datasets/ActBeCalf/train.pt
- datasets/ActBeCalf/val.pt
- datasets/ActBeCalf/test.pt
```

### Verificar Resultado

```python
import torch

train_data = torch.load('datasets/ActBeCalf/train.pt')
print(f"Samples shape: {train_data['samples'].shape}")  # (N, 3, 100)
print(f"Labels shape: {train_data['labels'].shape}")    # (N,)
print(f"Labels únicos: {torch.unique(train_data['labels'])}")
```

---

## Passo 3: Criar Configuração

### Template de Configuração

Criar arquivo: `TFC-pretraining/code/config_files/ActBeCalf_Configs.py`

```python
class Config(object):
    def __init__(self):
        # Model configs
        self.input_channels = 3  # X, Y, Z
        self.increased_dim = 1
        self.final_out_channels = 128
        self.num_classes = 21  # Número de comportamentos
        self.num_classes_target = 21
        self.dropout = 0.35

        # Temporal length
        self.TSlength_aligned = 100  # 4 segundos a 25Hz

        # Training configs
        self.num_epoch = 40

        # Optimizer
        self.optimizer = 'adam'
        self.beta1 = 0.9
        self.beta2 = 0.99
        self.lr = 3e-4

        # Data parameters
        self.drop_last = True
        self.batch_size = 128
        self.target_batch_size = 60

        # Loss configs
        self.Context_Cont = Context_Cont_configs()
        self.TC = TC()
        self.augmentation = augmentations()

class augmentations(object):
    def __init__(self):
        self.jitter_scale_ratio = 1.1
        self.jitter_ratio = 0.8
        self.max_seg = 8

class Context_Cont_configs(object):
    def __init__(self):
        self.temperature = 0.2
        self.use_cosine_similarity = True

class TC(object):
    def __init__(self):
        self.hidden_dim = 100
        self.timesteps = 6
```

### Parâmetros a Ajustar

| Parâmetro | Valor ActBeCalf | Como Ajustar |
|-----------|-----------------|--------------|
| `input_channels` | 3 | Número de canais do seu dataset |
| `num_classes` | 21 | Número de classes |
| `TSlength_aligned` | 100 | Tamanho da janela (amostras) |
| `batch_size` | 128 | Ajustar conforme memória GPU |
| `target_batch_size` | 60 | Ajustar conforme tamanho do dataset de fine-tuning |

### Cálculo de TSlength_aligned

```python
# Para ActBeCalf:
# Taxa de amostragem: 25 Hz
# Janela desejada: 4 segundos
TSlength_aligned = 25 * 4 = 100

# Para outro dataset:
# Taxa de amostragem: 50 Hz
# Janela desejada: 2 segundos
TSlength_aligned = 50 * 2 = 100
```

---

## Passo 4: Validar Dados

### Checklist de Validação

```python
import torch
import numpy as np

# 1. Carregar dados
train_data = torch.load('datasets/ActBeCalf/train.pt')
val_data = torch.load('datasets/ActBeCalf/val.pt')
test_data = torch.load('datasets/ActBeCalf/test.pt')

# 2. Verificar shapes
assert train_data['samples'].shape[1] == 3, "Deve ter 3 canais"
assert train_data['samples'].shape[2] == 100, "Deve ter 100 timesteps"
assert train_data['samples'].shape[0] == train_data['labels'].shape[0], "Samples e labels devem ter mesmo número"

# 3. Verificar labels
labels = train_data['labels']
assert labels.min() >= 0, "Labels devem começar em 0"
assert labels.max() < 21, "Labels devem ser < num_classes"
assert len(torch.unique(labels)) == 21, "Deve ter 21 classes"

# 4. Verificar valores
samples = train_data['samples']
assert not torch.isnan(samples).any(), "Não deve ter NaN"
assert not torch.isinf(samples).any(), "Não deve ter Inf"

# 5. Verificar normalização (aproximadamente)
for i in range(3):
    mean = samples[:, i, :].mean().item()
    std = samples[:, i, :].std().item()
    print(f"Canal {i}: mean={mean:.3f}, std={std:.3f}")
    # Esperado: mean ≈ 0, std ≈ 1

# 6. Verificar distribuição
print("Distribuição de classes (train):")
unique, counts = torch.unique(labels, return_counts=True)
for u, c in zip(unique, counts):
    print(f"  Classe {u}: {c} amostras ({c/len(labels)*100:.1f}%)")
```

---

## Passo 5: Treinar

### Pré-treinamento

```bash
cd TFC-pretraining/code/TFC

python main.py \
    --pretrain_dataset ActBeCalf \
    --target_dataset ActBeCalf \
    --training_mode pre_train \
    --run_description run1 \
    --seed 42
```

### Fine-tuning

```bash
python main.py \
    --pretrain_dataset ActBeCalf \
    --target_dataset ActBeCalf \
    --training_mode fine_tune_test \
    --run_description run1 \
    --seed 42
```

### Verificar Treinamento

```python
# Verificar logs
import os
log_dir = "experiments_logs/ActBeCalf_2_ActBeCalf/run1/pre_train_seed_42_2layertransformer"
log_file = [f for f in os.listdir(log_dir) if f.startswith('logs_')][0]

with open(os.path.join(log_dir, log_file), 'r') as f:
    print(f.read())
```

---

## Exemplo Completo: ActBeCalf

### 1. Preparar Dados

```bash
# Assumindo que você tem:
# - data/actbecalf.csv com colunas x, y, z, label
```

### 2. Pré-processar

```bash
cd TFC-pretraining/data_processing

# Para pré-treinamento (overlap 50%)
python preprocess_actbecalf_tfc.py \
    --csv_path ../../data/actbecalf.csv \
    --output_dir ../../datasets/ActBeCalf_pretrain \
    --window_size 100 \
    --strategy overlap \
    --overlap 0.5

# Para fine-tuning (pureza 100%)
python preprocess_actbecalf_tfc.py \
    --csv_path ../../data/actbecalf.csv \
    --output_dir ../../datasets/ActBeCalf_finetune \
    --window_size 100 \
    --strategy pure
```

### 3. Criar Configuração

```python
# TFC-pretraining/code/config_files/ActBeCalf_Configs.py
# (já criado, ver seção anterior)
```

### 4. Ajustar Caminhos

No `main.py`, verificar que os caminhos estão corretos:

```python
# main.py
sourcedata_path = f"../../datasets/{pretrain_dataset}"  # ActBeCalf_pretrain
targetdata_path = f"../../datasets/{target_dataset}"    # ActBeCalf_finetune
```

### 5. Treinar

```bash
# Pré-treinamento
python main.py \
    --pretrain_dataset ActBeCalf \
    --target_dataset ActBeCalf \
    --training_mode pre_train \
    --run_description actbecalf_pretrain

# Fine-tuning
python main.py \
    --pretrain_dataset ActBeCalf \
    --target_dataset ActBeCalf \
    --training_mode fine_tune_test \
    --run_description actbecalf_finetune
```

---

## Troubleshooting

### Erro: "Labels out of expected range"

**Causa**: Labels não começam em 0 ou não são consecutivos

**Solução**:
```python
# Remapear labels para começar em 0
unique_labels = sorted(df['label'].unique())
label_mapping = {old: new for new, old in enumerate(unique_labels)}
df['label'] = df['label'].map(label_mapping)
```

### Erro: "Mismatch: predictions has X classes, but config expects Y"

**Causa**: `num_classes_target` não corresponde ao número real de classes

**Solução**:
```python
# No config, ajustar:
target_train_data = torch.load("datasets/ActBeCalf/train.pt")
num_classes = len(torch.unique(target_train_data["labels"]))
configs.num_classes_target = num_classes
```

### Erro: "CUDA out of memory"

**Causa**: Batch size muito grande

**Solução**:
```python
# Reduzir batch size no config
configs.batch_size = 64  # ou menor
configs.target_batch_size = 32
```

### Dados não normalizados

**Solução**: Verificar se normalização foi aplicada no pré-processamento

```python
# Re-processar com normalização
python preprocess_actbecalf_tfc.py ...  # (sem --no_normalize)
```

---

## Checklist Final

Antes de começar o treinamento, verifique:

- [ ] Dados pré-processados e salvos em formato `.pt`
- [ ] Configuração criada com parâmetros corretos
- [ ] Labels começam em 0 e são consecutivos
- [ ] Dados normalizados (mean ≈ 0, std ≈ 1)
- [ ] Shapes corretos: `(N, C, T)` para TFC
- [ ] Split train/val/test balanceado
- [ ] Caminhos corretos no `main.py`
- [ ] GPU disponível (se usar CUDA)

---

## Próximos Passos

- 📖 [Configurações](09_configuracoes.md) - Ajustar parâmetros
- 📖 [Treinamento](10_treinamento.md) - Detalhes do treinamento
- 📖 [Estratégias de Janelamento](04_janelamento.md) - Escolher estratégia adequada

---

[← Voltar ao Índice](README.md) | [Anterior: PatchTST](07_patchtst_implementacao.md) | [Próximo: Configurações →](09_configuracoes.md)
