# Configurações

## 📋 Sumário

1. [Estrutura de Configuração](#estrutura-de-configuração)
2. [Parâmetros do Modelo](#parâmetros-do-modelo)
3. [Parâmetros de Treinamento](#parâmetros-de-treinamento)
4. [Parâmetros de Dados](#parâmetros-de-dados)
5. [Parâmetros de Loss](#parâmetros-de-loss)
6. [Parâmetros de Augmentation](#parâmetros-de-augmentation)
7. [Ajustes Recomendados](#ajustes-recomendados)

---

## Estrutura de Configuração

### Template

```python
class Config(object):
    def __init__(self):
        # Model configs
        self.input_channels = 3
        self.TSlength_aligned = 100
        self.num_classes = 21
        self.num_classes_target = 21

        # Training configs
        self.num_epoch = 40
        self.batch_size = 128
        self.target_batch_size = 60
        self.lr = 3e-4

        # Loss configs
        self.Context_Cont = Context_Cont_configs()
        self.augmentation = augmentations()
```

---

## Parâmetros do Modelo

### `input_channels`

**Descrição**: Número de canais/variáveis do dataset

**Valores**:
- ActBeCalf: `3` (X, Y, Z)
- SleepEEG: `1` (univariado)
- HAR: `9` (múltiplos sensores)

**Como ajustar**:
```python
# Contar número de colunas (exceto label)
self.input_channels = len(['x', 'y', 'z'])  # 3
```

### `TSlength_aligned`

**Descrição**: Comprimento temporal das janelas (em amostras)

**Cálculo**:
```python
# Para ActBeCalf: 25 Hz, janela de 4 segundos
TSlength_aligned = 25 * 4 = 100

# Para outro dataset: 50 Hz, janela de 2 segundos
TSlength_aligned = 50 * 2 = 100
```

**Recomendações**:
- Mínimo: 50 amostras
- Máximo: 200-300 amostras (depende da memória)
- Deve corresponder ao `window_size` usado no pré-processamento

### `num_classes` e `num_classes_target`

**Descrição**: Número de classes do dataset

**Diferença**:
- `num_classes`: Dataset de pré-treinamento
- `num_classes_target`: Dataset de fine-tuning

**Como ajustar**:
```python
# Contar classes únicas
labels = torch.load('train.pt')['labels']
num_classes = len(torch.unique(labels))
self.num_classes = num_classes
self.num_classes_target = num_classes
```

### `dropout`

**Descrição**: Taxa de dropout

**Valores típicos**: `0.35` (TFC padrão)

**Ajustes**:
- Overfitting: Aumentar para `0.5`
- Underfitting: Reduzir para `0.2`

---

## Parâmetros de Treinamento

### `num_epoch`

**Descrição**: Número de épocas de treinamento

**Valores típicos**:
- Pré-treinamento: `40-100`
- Fine-tuning: `20-40`

**Ajustes**:
- Dataset grande: Mais épocas
- Dataset pequeno: Menos épocas (evitar overfitting)

### `batch_size`

**Descrição**: Tamanho do batch para pré-treinamento

**Valores típicos**: `64-256`

**Ajustes**:
- GPU pequena: `64`
- GPU média: `128`
- GPU grande: `256`

**Impacto**:
- Batch maior: Treinamento mais estável, mas requer mais memória
- Batch menor: Mais ruído, mas menos memória

### `target_batch_size`

**Descrição**: Tamanho do batch para fine-tuning

**Valores típicos**: `32-128`

**Geralmente menor que `batch_size`** porque dataset de fine-tuning é menor.

### `lr` (Learning Rate)

**Descrição**: Taxa de aprendizado

**Valores típicos**: `1e-4` a `1e-3`

**TFC padrão**: `3e-4`

**Ajustes**:
- Treinamento instável: Reduzir para `1e-4`
- Convergência lenta: Aumentar para `5e-4` (com cuidado)

### `beta1` e `beta2`

**Descrição**: Parâmetros do Adam optimizer

**Valores padrão**:
- `beta1 = 0.9`
- `beta2 = 0.99`

**Geralmente não precisa ajustar**.

---

## Parâmetros de Dados

### `drop_last`

**Descrição**: Descartar último batch incompleto

**Valores**: `True` ou `False`

**Recomendação**: `True` (evita problemas com batch normalization)

---

## Parâmetros de Loss

### `Context_Cont.temperature`

**Descrição**: Temperatura para NT-Xent loss

**Valores típicos**: `0.1` a `0.5`

**TFC padrão**: `0.2`

**Efeito**:
- **Temperatura baixa** (0.1): Contraste mais forte, mais difícil
- **Temperatura alta** (0.5): Contraste mais suave, mais fácil

**Ajustes**:
- Loss muito alta: Aumentar temperatura
- Modelo não aprende: Reduzir temperatura

### `Context_Cont.use_cosine_similarity`

**Descrição**: Usar similaridade cosseno ou produto interno

**Valores**: `True` ou `False`

**Recomendação**: `True` (padrão)

---

## Parâmetros de Augmentation

### `augmentation.jitter_ratio`

**Descrição**: Desvio padrão do ruído gaussiano (jitter)

**Valores típicos**: `0.5` a `1.5`

**TFC padrão**: `0.8`

**Ajustes**:
- Dados muito ruidosos: Reduzir para `0.5`
- Dados muito limpos: Aumentar para `1.2`

### `augmentation.jitter_scale_ratio`

**Descrição**: Desvio padrão do fator de escala

**Valores típicos**: `1.0` a `2.0`

**TFC padrão**: `1.1`

**Uso**: Para SimCLR (não usado no TFC padrão)

### `augmentation.max_seg`

**Descrição**: Número máximo de segmentos para permutação

**Valores típicos**: `5` a `12`

**TFC padrão**: `8`

**Uso**: Para permutação temporal (não usado no TFC padrão)

---

## Ajustes Recomendados

### Para Dataset Pequeno (< 10k amostras)

```python
self.batch_size = 64
self.target_batch_size = 32
self.num_epoch = 60  # Mais épocas
self.dropout = 0.5   # Mais dropout
self.lr = 1e-4       # Learning rate menor
```

### Para Dataset Grande (> 100k amostras)

```python
self.batch_size = 256
self.target_batch_size = 128
self.num_epoch = 30   # Menos épocas
self.dropout = 0.3    # Menos dropout
self.lr = 5e-4       # Learning rate maior
```

### Para Séries Longas (> 200 timesteps)

```python
self.TSlength_aligned = 200
# Considerar usar PatchTST em vez de TFC padrão
```

### Para Muitas Classes (> 50)

```python
self.num_classes = 50
self.num_classes_target = 50
# Aumentar capacidade do classifier
# (modificar target_classifier no model.py)
```

### Para GPU com Pouca Memória

```python
self.batch_size = 32
self.target_batch_size = 16
# Reduzir TSlength_aligned se necessário
```

---

## Exemplo: ActBeCalf

```python
class Config(object):
    def __init__(self):
        # Model
        self.input_channels = 3      # X, Y, Z
        self.TSlength_aligned = 100 # 4 segundos a 25Hz
        self.num_classes = 21       # 21 comportamentos
        self.num_classes_target = 21
        self.dropout = 0.35

        # Training
        self.num_epoch = 40
        self.batch_size = 128
        self.target_batch_size = 60
        self.lr = 3e-4
        self.beta1 = 0.9
        self.beta2 = 0.99

        # Data
        self.drop_last = True

        # Loss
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

---

## Checklist de Configuração

Antes de treinar, verifique:

- [ ] `input_channels` corresponde ao número de canais
- [ ] `TSlength_aligned` corresponde ao `window_size` do pré-processamento
- [ ] `num_classes` corresponde ao número real de classes
- [ ] `batch_size` cabe na memória da GPU
- [ ] `lr` está em range razoável (1e-4 a 1e-3)
- [ ] `temperature` está entre 0.1 e 0.5
- [ ] Parâmetros de augmentation são apropriados para o dataset

---

## Próximos Passos

- 📖 [Treinamento](10_treinamento.md) - Como usar essas configurações
- 📖 [Adaptação para Novo Dataset](08_adaptacao_dataset.md) - Criar configuração para seu dataset
- 📖 [Implementação TFC](05_tfc_implementacao.md) - Entender como os parâmetros são usados

---

[← Voltar ao Índice](README.md) | [Anterior: Adaptação](08_adaptacao_dataset.md) | [Próximo: Treinamento →](10_treinamento.md)
