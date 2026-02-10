# Visão Geral dos Modelos

## 📋 Sumário

1. [TFC (Time-Frequency Contrastive)](#tfc-time-frequency-contrastive)
2. [SimCLR](#simclr)
3. [PatchTST](#patchtst)
4. [Comparação](#comparação)
5. [Quando Usar Cada Um](#quando-usar-cada-um)

---

## TFC (Time-Frequency Contrastive)

### Conceito Principal

O TFC é um método de **aprendizado auto-supervisionado** que explora o contraste entre representações no **domínio temporal** e no **domínio frequência** de séries temporais.

### Arquitetura

```
Input (Temporal) ──> Transformer Encoder ──> Projector ──> z_time
                                                              │
                                                              ├──> Contrastive Loss
                                                              │
Input (Frequency) ──> FFT ──> Transformer Encoder ──> Projector ──> z_freq
```

**Componentes principais**:
1. **Encoder Temporal**: Transformer que processa o sinal no domínio do tempo
2. **Encoder Frequência**: FFT + Transformer que processa o sinal no domínio da frequência
3. **Projectors**: MLPs que projetam representações para espaço de contraste
4. **Loss Function**: Combina contraste temporal, frequência e cross-domain

### Características

- ✅ Explora dualidade tempo-frequência
- ✅ Não requer labels para pré-treinamento
- ✅ Eficaz para transfer learning
- ✅ Funciona bem com séries temporais univariadas e multivariadas

### Loss Function

A loss do TFC combina três componentes:

```
Loss = λ * (L_temporal + L_freq) + L_cross_domain
```

Onde:
- `L_temporal`: Contraste entre augmentações temporais
- `L_freq`: Contraste entre augmentações frequência
- `L_cross_domain`: Contraste entre representações tempo e frequência

---

## SimCLR

### Conceito Principal

SimCLR (Simple Framework for Contrastive Learning) é um framework genérico de **aprendizado contrastivo** que maximiza a similaridade entre diferentes augmentações da mesma amostra.

### Arquitetura

```
Input ──> Augmentation 1 ──> Base Encoder ──> Projection Head ──> z1
                                                                    │
                                                                    ├──> NT-Xent Loss
                                                                    │
Input ──> Augmentation 2 ──> Base Encoder ──> Projection Head ──> z2
```

**Componentes principais**:
1. **Base Encoder**: CNN 1D (para séries temporais) que extrai features
2. **Projection Head**: MLP que projeta features para espaço de contraste
3. **Augmentations**: Transformações aleatórias (jitter, scaling, rotation, etc.)
4. **NT-Xent Loss**: Normalized Temperature-scaled Cross Entropy Loss

### Características

- ✅ Framework simples e genérico
- ✅ Forte dependência de augmentações eficazes
- ✅ Originalmente para imagens, adaptado para séries temporais
- ✅ Requer batch size grande para funcionar bem

### Adaptação para Séries Temporais

A implementação aqui usa:
- **Base Model**: CNN 1D com 3 camadas (32, 64, 96 filtros)
- **Augmentations**: Jitter, scaling, rotation, negation, time-flip, permutation
- **Loss**: NT-Xent com temperatura ajustável

---

## PatchTST

### Conceito Principal

PatchTST (Patch-based Time Series Transformer) divide séries temporais em **patches** menores que servem como tokens para um Transformer, similar ao Vision Transformer (ViT) para imagens.

### Arquitetura

```
Input ──> Patches ──> Patch Embedding ──> Transformer Encoder ──> Head
```

**Processo de Patch**:
1. **Sliding Window**: Divide série em patches de tamanho fixo
2. **Padding Simétrico**: Replica último valor para garantir número inteiro de patches
3. **Patch Embedding**: Converte cada patch em embedding vetorial
4. **Transformer**: Processa sequência de patches
5. **Head**: Task-specific (classificação, forecast, etc.)

### Características

- ✅ Eficiente para séries longas (divide em patches menores)
- ✅ Permite pré-treinamento com masking (similar a BERT)
- ✅ Escalável para séries multivariadas
- ✅ Pode ser integrado como encoder em outros frameworks

### Integração com TFC

O PatchTST pode substituir o encoder temporal do TFC:

```
TFC_PatchTST:
  - Encoder Temporal: PatchTST (substitui TransformerEncoder)
  - Encoder Frequência: Mantém FFT + TransformerEncoder original
  - Loss: Mantém estrutura de contraste do TFC
```

---

## Comparação

| Característica | TFC | SimCLR | PatchTST |
|---------------|-----|--------|----------|
| **Domínios** | Tempo + Frequência | Apenas Tempo | Apenas Tempo |
| **Encoder** | Transformer | CNN 1D | Transformer (patch-based) |
| **Augmentations** | Simples (jitter) | Múltiplas (jitter, rotation, etc.) | Masking (pré-treinamento) |
| **Pré-treinamento** | Contraste tempo-freq | Contraste augmentações | Masked reconstruction |
| **Complexidade** | Média | Baixa | Alta |
| **Eficiência** | Boa | Boa | Muito boa (patches) |
| **Transfer Learning** | Excelente | Bom | Excelente |

---

## Quando Usar Cada Um

### Use TFC quando:
- ✅ Você quer explorar informações frequência
- ✅ O dataset é pequeno (TFC é eficiente)
- ✅ Você precisa de transfer learning entre datasets diferentes
- ✅ Você quer uma solução que não depende muito de augmentações

### Use SimCLR quando:
- ✅ Você tem um dataset grande
- ✅ Você pode criar augmentações eficazes para seu domínio
- ✅ Você quer uma solução simples e direta
- ✅ Você tem recursos computacionais para batch sizes grandes

### Use PatchTST quando:
- ✅ Você tem séries temporais longas
- ✅ Você quer eficiência computacional
- ✅ Você quer pré-treinamento com masking
- ✅ Você quer integrar com outros frameworks (ex: TFC)

### Use TFC_PatchTST quando:
- ✅ Você quer combinar eficiência do PatchTST com dualidade tempo-freq do TFC
- ✅ Você tem séries longas e quer explorar frequência também
- ✅ Você quer o melhor dos dois mundos

---

## Próximos Passos

- 📖 [Formato de Dados](02_formato_dados.md) - Entenda o formato esperado por cada modelo
- 📖 [Implementação TFC](05_tfc_implementacao.md) - Detalhes técnicos do TFC
- 📖 [Implementação SimCLR](06_simclr_implementacao.md) - Detalhes técnicos do SimCLR
- 📖 [Implementação PatchTST](07_patchtst_implementacao.md) - Detalhes técnicos do PatchTST

---

[← Voltar ao Índice](README.md) | [Próximo: Formato de Dados →](02_formato_dados.md)
