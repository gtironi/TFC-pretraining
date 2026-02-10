# Estratégias de Janelamento

## 📋 Sumário

1. [Conceitos Fundamentais](#conceitos-fundamentais)
2. [Janelas Sem Overlap](#janelas-sem-overlap)
3. [Janelas Com Overlap](#janelas-com-overlap)
4. [Janelas Puras (100% Pureza)](#janelas-puras-100-pureza)
5. [Janelas Com Threshold de Pureza](#janelas-com-threshold-de-pureza)
6. [Comparação e Justificativas](#comparação-e-justificativas)
7. [Implementação](#implementação)

---

## Conceitos Fundamentais

### O que é Janelamento?

**Janelamento** é o processo de dividir uma série temporal longa em segmentos menores (janelas) de tamanho fixo para processamento.

### Parâmetros Importantes

- **window_size**: Tamanho da janela em amostras (ex: 100 = 4 segundos a 25Hz)
- **stride**: Passo entre janelas (ex: 50 = 50% overlap)
- **purity**: Porcentagem de pontos na janela com o mesmo label

### Exemplo Visual

```
Série temporal: [0,0,0,0,1,1,1,1,2,2,2,2,3,3,3,3]
Labels:         [A,A,A,A,B,B,B,B,C,C,C,C,D,D,D,D]

Janela 1: [0,0,0,0] → Label: A (pureza 100%)
Janela 2: [0,0,0,1] → Label: ? (pureza 75% A, 25% B)
Janela 3: [1,1,1,1] → Label: B (pureza 100%)
```

---

## Janelas Sem Overlap

### Conceito

Criar janelas **consecutivas** sem sobreposição. Cada ponto da série aparece em exatamente uma janela.

### Algoritmo

```python
def create_non_overlapping_windows(data, labels, window_size):
    """
    Args:
        data: (N, C) - N amostras, C canais
        labels: (N,) - labels correspondentes
        window_size: tamanho da janela

    Returns:
        windows: (num_windows, window_size, C)
        window_labels: (num_windows,)
    """
    num_windows = len(data) // window_size
    windows = []
    window_labels = []

    for i in range(num_windows):
        start_idx = i * window_size
        end_idx = start_idx + window_size
        window = data[start_idx:end_idx]
        windows.append(window)
        # Label = moda dos labels na janela
        window_labels.append(mode(labels[start_idx:end_idx]))

    return np.array(windows), np.array(window_labels)
```

### Características

- ✅ **Simples**: Fácil de implementar
- ✅ **Eficiente**: Cada ponto usado uma vez
- ✅ **Determinístico**: Sem ambiguidade
- ❌ **Pode perder dados**: Resto da divisão é descartado
- ❌ **Pode ter mistura de labels**: Janelas em transições

### Exemplo

```python
# Dados: 1000 amostras, window_size = 100
# Resultado: 10 janelas (1000 // 100 = 10)
# Dados perdidos: 0 (divisão exata)

windows.shape = (10, 100, 3)
window_labels.shape = (10,)
```

### Quando Usar

- ✅ Quando você tem dados abundantes
- ✅ Quando não precisa maximizar uso dos dados
- ✅ Para debug/testes rápidos
- ✅ Quando pureza não é crítica

---

## Janelas Com Overlap

### Conceito

Criar janelas com **sobreposição** entre elas. Cada janela avança por um `stride` menor que `window_size`.

### Algoritmo

```python
def create_overlapping_windows(data, labels, window_size, stride):
    """
    Args:
        data: (N, C)
        labels: (N,)
        window_size: tamanho da janela
        stride: passo entre janelas (stride < window_size = overlap)

    Returns:
        windows: (num_windows, window_size, C)
        window_labels: (num_windows,)
    """
    windows = []
    window_labels = []

    i = 0
    while i + window_size <= len(data):
        window = data[i:i+window_size]
        windows.append(window)
        window_labels.append(mode(labels[i:i+window_size]))
        i += stride  # Avançar pelo stride (não pelo window_size)

    return np.array(windows), np.array(window_labels)
```

### Cálculo de Overlap

```python
# Overlap de 50%:
stride = window_size * (1 - overlap)
stride = 100 * (1 - 0.5) = 50

# Overlap de 75%:
stride = 100 * (1 - 0.75) = 25
```

### Características

- ✅ **Mais dados**: Aumenta número de janelas
- ✅ **Melhor para treino**: Mais exemplos
- ✅ **Captura transições**: Janelas cobrem áreas de transição
- ❌ **Redundância**: Mesmos dados em múltiplas janelas
- ❌ **Pode ter mistura**: Janelas em transições ainda têm mistura

### Exemplo

```python
# Dados: 1000 amostras, window_size = 100, stride = 50 (50% overlap)
# Número de janelas: (1000 - 100) // 50 + 1 = 19 janelas
# Dados usados: 19 * 50 = 950 amostras (com overlap)

windows.shape = (19, 100, 3)
window_labels.shape = (19,)
```

### Quando Usar

- ✅ Quando você tem poucos dados
- ✅ Quando quer aumentar dataset de treino
- ✅ Para data augmentation
- ✅ Quando precisa capturar padrões em transições

---

## Janelas Puras (100% Pureza)

### Conceito

Criar janelas garantindo que **todos os pontos** dentro da janela pertencem à **mesma classe** (pureza 100%).

### Algoritmo

```python
def create_pure_windows(data, labels, window_size):
    """
    Args:
        data: (N, C)
        labels: (N,)
        window_size: tamanho da janela

    Returns:
        windows: (num_windows, window_size, C)
        window_labels: (num_windows,)
    """
    windows = []
    window_labels = []

    i = 0
    while i + window_size <= len(data):
        window_data = data[i:i+window_size]
        window_labels_slice = labels[i:i+window_size]

        # Verificar pureza: todos os labels devem ser iguais
        unique_labels = np.unique(window_labels_slice)
        if len(unique_labels) == 1:
            # Janela pura: adicionar
            windows.append(window_data)
            window_labels.append(unique_labels[0])
            i += window_size  # Avançar pelo tamanho completo
        else:
            # Janela não pura: avançar 1 amostra e tentar novamente
            i += 1

    return np.array(windows), np.array(window_labels)
```

### Características

- ✅ **Pureza garantida**: 100% dos pontos têm mesmo label
- ✅ **Sem ambiguidade**: Labels claros para classificação
- ✅ **Ideal para fine-tuning**: Precisão de labels essencial
- ❌ **Menos janelas**: Algumas posições são descartadas
- ❌ **Pode perder dados**: Especialmente em transições frequentes

### Exemplo

```python
# Dados com transições frequentes:
# Labels: [A,A,A,B,B,B,C,C,C,D,D,D,...]
# window_size = 100

# Janela 1: [A,A,...,A] (100 A's) → ✅ Adicionada, avança 100
# Janela 2: [A,A,...,A,B] (99 A's, 1 B) → ❌ Rejeitada, avança 1
# Janela 3: [A,...,A,B] (98 A's, 2 B's) → ❌ Rejeitada, avança 1
# ...
# Janela N: [B,B,...,B] (100 B's) → ✅ Adicionada, avança 100

# Resultado: Menos janelas que non-overlap, mas todas puras
```

### Quando Usar

- ✅ **Fine-tuning supervisionado**: Quando precisão de labels é crítica
- ✅ **Classificação comportamental**: Quando transições são frequentes
- ✅ **Quando pureza é mais importante que quantidade**
- ✅ **Para evitar confusão do modelo** com labels misturados

### Justificativa Científica

Para classificação comportamental (como ActBeCalf):
- **Comportamentos são discretos**: Um bezerro está fazendo UMA ação por vez
- **Transições são rápidas**: Mudanças entre comportamentos são instantâneas
- **Labels misturados são ruído**: Uma janela com 50% "lying" e 50% "standing" não representa nenhum comportamento real
- **Pureza melhora aprendizado**: Modelo aprende representações mais claras de cada comportamento

---

## Janelas Com Threshold de Pureza

### Conceito

Criar janelas com **threshold de pureza** (ex: 95%). Permite pequena mistura de classes.

### Algoritmo

```python
def create_pure_windows_threshold(data, labels, window_size, purity_threshold=0.95):
    """
    Args:
        data: (N, C)
        labels: (N,)
        window_size: tamanho da janela
        purity_threshold: threshold de pureza (0.95 = 95%)

    Returns:
        windows: (num_windows, window_size, C)
        window_labels: (num_windows,)
    """
    windows = []
    window_labels = []

    i = 0
    while i + window_size <= len(data):
        window_data = data[i:i+window_size]
        window_labels_slice = labels[i:i+window_size]

        # Calcular pureza
        unique, counts = np.unique(window_labels_slice, return_counts=True)
        max_count = np.max(counts)
        purity = max_count / window_size

        if purity >= purity_threshold:
            # Janela suficientemente pura
            dominant_label = unique[np.argmax(counts)]
            windows.append(window_data)
            window_labels.append(dominant_label)
            i += window_size // 2  # Overlap de 50% mesmo com pureza
        else:
            i += 1

    return np.array(windows), np.array(window_labels)
```

### Características

- ✅ **Balance**: Entre pureza e quantidade de dados
- ✅ **Permite transições graduais**: Útil para comportamentos que mudam gradualmente
- ✅ **Mais janelas que pureza 100%**: Ainda descarta menos dados
- ❌ **Ainda tem alguma mistura**: Não é 100% puro
- ❌ **Threshold arbitrário**: Precisa escolher valor adequado

### Exemplo

```python
# window_size = 100, purity_threshold = 0.95
# Janela com 96 A's e 4 B's:
purity = 96 / 100 = 0.96 >= 0.95 → ✅ Aceita, label = A

# Janela com 94 A's e 6 B's:
purity = 94 / 100 = 0.94 < 0.95 → ❌ Rejeita
```

### Quando Usar

- ✅ Quando transições são graduais (não instantâneas)
- ✅ Quando você quer balance entre pureza e quantidade
- ✅ Para comportamentos que podem se sobrepor ligeiramente
- ✅ Quando 100% pureza resulta em muito poucos dados

---

## Comparação e Justificativas

### Tabela Comparativa

| Estratégia | Janelas | Pureza | Overlap | Uso de Dados | Quando Usar |
|------------|---------|--------|---------|--------------|-------------|
| **Non-overlap** | Média | Variável | 0% | 100% (sem resto) | Debug, dados abundantes |
| **Overlap 50%** | Alta | Variável | 50% | >100% (redundante) | Poucos dados, augmentation |
| **Pureza 100%** | Baixa | 100% | Variável | <100% (descarta) | Fine-tuning, precisão crítica |
| **Pureza 95%** | Média | 95% | 50% | <100% (descarta) | Balance pureza/quantidade |

### Justificativas para ActBeCalf

#### Para Pré-treinamento (Unsupervised)

**Recomendação**: **Overlap 50%** ou **Non-overlap**

**Justificativa**:
- Pré-treinamento não precisa de labels precisos
- Mais dados = melhor aprendizado de representações
- Overlap aumenta dataset e ajuda augmentation
- Mistura de labels não é problema (não usa labels)

#### Para Fine-tuning (Supervised)

**Recomendação**: **Pureza 100%** ou **Pureza 95%**

**Justificativa**:
- Fine-tuning usa labels para treinar classificador
- Labels misturados confundem o modelo
- Comportamentos são discretos (não graduais)
- Pureza garante que cada janela representa um comportamento real

### Exemplo Numérico

```python
# Dados: 100.000 amostras, window_size = 100

# Non-overlap:
num_windows = 100.000 // 100 = 1.000 janelas

# Overlap 50% (stride=50):
num_windows = (100.000 - 100) // 50 + 1 = 1.999 janelas

# Pureza 100% (assumindo 20% de transições):
# ~80% das posições geram janelas puras
num_windows ≈ 1.000 * 0.8 = 800 janelas

# Pureza 95%:
num_windows ≈ 1.000 * 0.9 = 900 janelas (com overlap 50%)
```

---

## Implementação

### Código Completo

Ver arquivo: `TFC-pretraining/data_processing/windowing_utils.py`

### Uso Prático

```python
from windowing_utils import (
    create_non_overlapping_windows,
    create_overlapping_windows,
    create_pure_windows,
    create_pure_windows_threshold
)

# 1. Non-overlap
windows, labels = create_non_overlapping_windows(
    data, labels, window_size=100
)

# 2. Overlap 50%
stride = int(100 * (1 - 0.5))  # 50
windows, labels = create_overlapping_windows(
    data, labels, window_size=100, stride=stride
)

# 3. Pureza 100%
windows, labels = create_pure_windows(
    data, labels, window_size=100
)

# 4. Pureza 95%
windows, labels = create_pure_windows_threshold(
    data, labels, window_size=100, purity_threshold=0.95
)
```

### Integração com Pré-processamento

Ver: `TFC-pretraining/data_processing/preprocess_actbecalf_tfc.py`

```python
# Exemplo de uso no pré-processamento
if windowing_strategy == 'non_overlap':
    windows, window_labels = create_non_overlapping_windows(
        data, labels, window_size)
elif windowing_strategy == 'overlap':
    stride = int(window_size * (1 - overlap))
    windows, window_labels = create_overlapping_windows(
        data, labels, window_size, stride)
elif windowing_strategy == 'pure':
    windows, window_labels = create_pure_windows(
        data, labels, window_size)
elif windowing_strategy == 'pure_threshold':
    windows, window_labels = create_pure_windows_threshold(
        data, labels, window_size, purity_threshold)
```

---

## Resumo

| Estratégia | Pureza | Quantidade | Uso |
|------------|--------|------------|-----|
| Non-overlap | Variável | Média | Pré-treinamento, debug |
| Overlap | Variável | Alta | Pré-treinamento, augmentation |
| Pureza 100% | 100% | Baixa | Fine-tuning, precisão crítica |
| Pureza 95% | 95% | Média | Fine-tuning, balance |

**Recomendação para ActBeCalf**:
- **Pré-treinamento**: Overlap 50%
- **Fine-tuning**: Pureza 100%

---

## Próximos Passos

- 📖 [Pré-processamento de Dados](03_preprocessamento.md) - Pipeline completo
- 📖 [Adaptação para Novo Dataset](08_adaptacao_dataset.md) - Guia passo-a-passo
- 📖 [Treinamento](10_treinamento.md) - Como treinar com diferentes estratégias

---

[← Voltar ao Índice](README.md) | [Anterior: Formato de Dados](02_formato_dados.md) | [Próximo: Pré-processamento →](03_preprocessamento.md)
