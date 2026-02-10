# Implementação TFC

## 📋 Sumário

1. [Arquitetura](#arquitetura)
2. [Componentes Principais](#componentes-principais)
3. [Forward Pass](#forward-pass)
4. [Loss Functions](#loss-functions)
5. [Augmentations](#augmentations)
6. [Dataloader](#dataloader)
7. [Treinamento](#treinamento)

---

## Arquitetura

### Visão Geral

O TFC (Time-Frequency Contrastive) usa dois encoders paralelos:

```
Input Temporal (x_in_t) ──> Transformer Encoder ──> h_time ──> Projector ──> z_time
                                                                                │
                                                                                ├──> Contrastive Loss
                                                                                │
Input Frequency (x_in_f) ──> FFT ──> Transformer Encoder ──> h_freq ──> Projector ──> z_freq
```

### Código da Arquitetura

```python
class TFC(nn.Module):
    def __init__(self, configs):
        super(TFC, self).__init__()

        # Encoder Temporal
        encoder_layers_t = TransformerEncoderLayer(
            configs.TSlength_aligned,           # d_model
            dim_feedforward=2*configs.TSlength_aligned,  # dim_feedforward
            nhead=2                             # nhead
        )
        self.transformer_encoder_t = TransformerEncoder(encoder_layers_t, 2)

        # Projector Temporal
        self.projector_t = nn.Sequential(
            nn.Linear(configs.TSlength_aligned, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(),
            nn.Linear(256, 128)
        )

        # Encoder Frequência
        encoder_layers_f = TransformerEncoderLayer(
            configs.TSlength_aligned,
            dim_feedforward=2*configs.TSlength_aligned,
            nhead=2
        )
        self.transformer_encoder_f = TransformerEncoder(encoder_layers_f, 2)

        # Projector Frequência
        self.projector_f = nn.Sequential(
            nn.Linear(configs.TSlength_aligned, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(),
            nn.Linear(256, 128)
        )
```

---

## Componentes Principais

### 1. Encoder Temporal

**Função**: Processa sinal no domínio do tempo

**Arquitetura**:
- **Input**: `(batch_size, C, T)` → reshape para `(batch_size, T, C)` ou `(batch_size, T, T)`
- **TransformerEncoderLayer**:
  - `d_model = TSlength_aligned` (ex: 100)
  - `dim_feedforward = 2 * TSlength_aligned` (ex: 200)
  - `nhead = 2`
- **Número de camadas**: 2
- **Output**: `(batch_size, T, d_model)` → flatten para `(batch_size, T * d_model)`

### 2. Encoder Frequência

**Função**: Processa sinal no domínio da frequência

**Processo**:
1. **FFT**: Converter para frequência usando `torch.fft.fft().abs()`
2. **TransformerEncoderLayer**: Mesma arquitetura do encoder temporal
3. **Output**: `(batch_size, T, d_model)` → flatten

**Código**:
```python
# No dataloader:
self.x_data_f = fft.fft(self.x_data).abs()  # (N, C, T)

# No forward:
f = self.transformer_encoder_f(x_in_f)  # (batch, T, d_model)
h_freq = f.reshape(f.shape[0], -1)     # (batch, T * d_model)
```

### 3. Projectors

**Função**: Projetar representações para espaço de contraste

**Arquitetura**:
```
Input (T * d_model) ──> Linear(256) ──> BatchNorm ──> ReLU ──> Linear(128) ──> Output
```

**Propósito**: Reduzir dimensionalidade e criar representações contrastivas

---

## Forward Pass

### Inputs

```python
def forward(self, x_in_t, x_in_f):
    """
    Args:
        x_in_t: (batch_size, C, T) - domínio temporal
        x_in_f: (batch_size, C, T) - domínio frequência (já com FFT aplicado)

    Returns:
        h_time: (batch_size, T * d_model) - representação temporal
        z_time: (batch_size, 128) - projeção temporal
        h_freq: (batch_size, T * d_model) - representação frequência
        z_freq: (batch_size, 128) - projeção frequência
    """
```

### Processo

```python
# 1. Encoder Temporal
x = self.transformer_encoder_t(x_in_t)  # (batch, T, d_model)
h_time = x.reshape(x.shape[0], -1)      # (batch, T * d_model)
z_time = self.projector_t(h_time)       # (batch, 128)

# 2. Encoder Frequência
f = self.transformer_encoder_f(x_in_f)  # (batch, T, d_model)
h_freq = f.reshape(f.shape[0], -1)      # (batch, T * d_model)
z_freq = self.projector_f(h_freq)       # (batch, 128)

return h_time, z_time, h_freq, z_freq
```

---

## Loss Functions

### NTXentLoss (Normalized Temperature-scaled Cross Entropy)

**Base**: SimCLR loss function

**Processo**:
1. **Concatenar**: `[z_original, z_augmented]` → `(2*N, 128)`
2. **Similarity Matrix**: Calcular similaridade entre todos os pares
3. **Positives**: Diagonais da matriz (pares original-augmented)
4. **Negatives**: Todos os outros pares
5. **Loss**: Cross-entropy onde positives são classe 0

**Código**:
```python
def forward(self, zis, zjs):
    # Concatenar
    representations = torch.cat([zjs, zis], dim=0)  # (2*N, 128)

    # Similarity matrix
    similarity_matrix = self.similarity_function(representations, representations)

    # Positives (diagonais)
    l_pos = torch.diag(similarity_matrix, self.batch_size)
    r_pos = torch.diag(similarity_matrix, -self.batch_size)
    positives = torch.cat([l_pos, r_pos]).view(2 * self.batch_size, 1)

    # Negatives (todos os outros)
    negatives = similarity_matrix[self.mask_samples_from_same_repr].view(2 * self.batch_size, -1)

    # Logits
    logits = torch.cat((positives, negatives), dim=1)
    logits /= self.temperature  # Temperature scaling

    # Loss
    labels = torch.zeros(2 * self.batch_size).to(self.device).long()
    loss = self.criterion(logits, labels)

    return loss / (2 * self.batch_size)
```

### NTXentLoss_poly

**Variação**: Adiciona termo de "poly loss" para melhorar treinamento

```python
CE = self.criterion(logits, labels)
pt = torch.mean(onehot_label * F.softmax(logits, dim=-1))
epsilon = self.batch_size
loss = CE / (2 * self.batch_size) + epsilon * (1/self.batch_size - pt)
```

### Loss Total do TFC

```python
# Pré-treinamento
loss_t = nt_xent_criterion(h_t, h_t_aug)      # Contraste temporal
loss_f = nt_xent_criterion(h_f, h_f_aug)     # Contraste frequência
l_TF = nt_xent_criterion(z_t, z_f)           # Contraste cross-domain

lam = 0.2
loss = lam * (loss_t + loss_f) + l_TF
```

**Componentes**:
- `loss_t`: Maximiza similaridade entre augmentações temporais
- `loss_f`: Maximiza similaridade entre augmentações frequência
- `l_TF`: Maximiza similaridade entre representações tempo e frequência

---

## Augmentations

### Temporal Domain (TD)

**Função**: `DataTransform_TD`

**Augmentação usada**: **Jitter** (ruído gaussiano)

```python
def jitter(x, sigma=0.8):
    return x + np.random.normal(loc=0., scale=sigma, size=x.shape)
```

**Parâmetros**:
- `jitter_ratio`: Desvio padrão do ruído (ex: 0.8)

**Outras opções disponíveis**:
- `scaling`: Multiplicar por fator aleatório
- `permutation`: Permutar segmentos temporais
- `masking`: Mascarar parte dos dados

### Frequency Domain (FD)

**Função**: `DataTransform_FD`

**Augmentações**:
1. **Remove frequency**: Mascarar frequências aleatórias
2. **Add frequency**: Adicionar ruído em frequências aleatórias

```python
def remove_frequency(x, pertub_ratio=0.1):
    mask = torch.cuda.FloatTensor(x.shape).uniform_() > pertub_ratio
    return x * mask

def add_frequency(x, pertub_ratio=0.1):
    mask = torch.cuda.FloatTensor(x.shape).uniform_() > (1-pertub_ratio)
    max_amplitude = x.max()
    random_am = torch.rand(mask.shape) * (max_amplitude * 0.1)
    pertub_matrix = mask * random_am
    return x + pertub_matrix
```

---

## Dataloader

### Load_Dataset

**Função**: Carregar e preparar dados para treinamento

**Processo**:
1. Carregar dados do arquivo `.pt`
2. Alinhar comprimento temporal (`TSlength_aligned`)
3. Aplicar FFT para domínio frequência
4. Aplicar augmentações (apenas em pré-treinamento)

**Código**:
```python
class Load_Dataset(Dataset):
    def __init__(self, dataset, config, training_mode, subset=False):
        X_train = dataset["samples"]  # (N, C, T)
        y_train = dataset["labels"]   # (N,)

        # Alinhar comprimento
        X_train = X_train[:, :1, :int(config.TSlength_aligned)]

        # FFT
        self.x_data_f = fft.fft(self.x_data).abs()

        # Augmentations (apenas pré-treinamento)
        if training_mode == "pre_train":
            self.aug1 = DataTransform_TD(self.x_data, config)
            self.aug1_f = DataTransform_FD(self.x_data_f, config)

    def __getitem__(self, index):
        if self.training_mode == "pre_train":
            return (
                self.x_data[index],      # Original temporal
                self.y_data[index],      # Label
                self.aug1[index],        # Augmented temporal
                self.x_data_f[index],    # Original frequência
                self.aug1_f[index]       # Augmented frequência
            )
        else:
            # Fine-tuning: sem augmentação
            return (
                self.x_data[index],
                self.y_data[index],
                self.x_data[index],      # Mesmo que original
                self.x_data_f[index],
                self.x_data_f[index]     # Mesmo que original
            )
```

---

## Treinamento

### Pré-treinamento

**Objetivo**: Aprender representações sem labels

**Processo**:
```python
for batch_idx, (data, labels, aug1, data_f, aug1_f) in enumerate(train_loader):
    # Forward original
    h_t, z_t, h_f, z_f = model(data, data_f)

    # Forward augmented
    h_t_aug, z_t_aug, h_f_aug, z_f_aug = model(aug1, aug1_f)

    # Loss
    loss_t = nt_xent_criterion(h_t, h_t_aug)
    loss_f = nt_xent_criterion(h_f, h_f_aug)
    l_TF = nt_xent_criterion(z_t, z_f)

    loss = 0.2 * (loss_t + loss_f) + l_TF
    loss.backward()
    optimizer.step()
```

### Fine-tuning

**Objetivo**: Ajustar para tarefa específica com labels

**Processo**:
```python
for batch_idx, (data, labels, aug1, data_f, aug1_f) in enumerate(val_loader):
    # Forward
    h_t, z_t, h_f, z_f = model(data, data_f)

    # Concatenar representações
    fea_concat = torch.cat((z_t, z_f), dim=1)  # (batch, 256)

    # Classifier
    predictions = classifier(fea_concat)  # (batch, num_classes)

    # Loss supervisionada
    loss_p = criterion(predictions, labels)

    # Loss contrastiva (opcional, menor peso)
    loss_t = nt_xent_criterion(h_t, h_t_aug)
    loss_f = nt_xent_criterion(h_f, h_f_aug)
    l_TF = nt_xent_criterion(z_t, z_f)

    loss = loss_p + l_TF + 0.1 * (loss_t + loss_f)
    loss.backward()
    optimizer.step()
```

### Classifier

**Arquitetura**:
```python
class target_classifier(nn.Module):
    def __init__(self, configs):
        self.logits = nn.Linear(2*128, 64)  # 256 -> 64
        self.logits_simple = nn.Linear(64, configs.num_classes_target)

    def forward(self, emb):
        emb_flat = emb.reshape(emb.shape[0], -1)
        emb = torch.sigmoid(self.logits(emb_flat))
        pred = self.logits_simple(emb)
        return pred
```

---

## Parâmetros Importantes

### Configuração

```python
configs.TSlength_aligned = 100      # Comprimento temporal
configs.input_channels = 3           # Canais (X, Y, Z)
configs.batch_size = 128             # Batch size pré-treinamento
configs.target_batch_size = 60       # Batch size fine-tuning
configs.lr = 3e-4                    # Learning rate
configs.num_epoch = 40               # Épocas
configs.Context_Cont.temperature = 0.2  # Temperature para NT-Xent
```

### Ajustes Recomendados

- **TSlength_aligned**: Ajustar para tamanho da janela (ex: 100 para 4 segundos a 25Hz)
- **Temperature**: Valores menores (0.1-0.2) para contraste mais forte
- **Lambda (lam)**: Peso do contraste temporal/frequência (0.1-0.2)

---

## Próximos Passos

- 📖 [Treinamento](10_treinamento.md) - Como treinar o TFC
- 📖 [Configurações](09_configuracoes.md) - Ajustar parâmetros
- 📖 [Implementação PatchTST](07_patchtst_implementacao.md) - TFC com PatchTST

---

[← Voltar ao Índice](README.md) | [Anterior: Janelamento](04_janelamento.md) | [Próximo: SimCLR →](06_simclr_implementacao.md)
