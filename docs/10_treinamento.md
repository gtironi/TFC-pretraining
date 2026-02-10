# Treinamento

## 📋 Sumário

1. [Pré-treinamento TFC](#pré-treinamento-tfc)
2. [Fine-tuning TFC](#fine-tuning-tfc)
3. [Treinamento SimCLR](#treinamento-simclr)
4. [Treinamento PatchTST](#treinamento-patchtst)
5. [Treinamento TFC_PatchTST](#treinamento-tfc_patchtst)
6. [Monitoramento](#monitoramento)
7. [Troubleshooting](#troubleshooting)

---

## Pré-treinamento TFC

### Objetivo

Aprender representações gerais sem usar labels (self-supervised).

### Comando

```bash
cd TFC-pretraining/code/TFC

python main.py \
    --pretrain_dataset ActBeCalf \
    --target_dataset ActBeCalf \
    --training_mode pre_train \
    --run_description run1 \
    --seed 42
```

### Parâmetros

- `--pretrain_dataset`: Dataset para pré-treinamento
- `--target_dataset`: Dataset alvo (pode ser o mesmo)
- `--training_mode`: `pre_train`
- `--run_description`: Nome da execução
- `--seed`: Seed para reprodutibilidade

### Processo

1. **Carregar dados**: Dataset de pré-treinamento (sem labels necessários)
2. **Augmentações**: Aplicar jitter temporal e frequência
3. **Forward pass**:
   - Original: `h_t, z_t, h_f, z_f`
   - Augmented: `h_t_aug, z_t_aug, h_f_aug, z_f_aug`
4. **Loss**: `0.2 * (loss_t + loss_f) + l_TF`
5. **Backward**: Atualizar pesos

### Saída

```
experiments_logs/ActBeCalf_2_ActBeCalf/run1/pre_train_seed_42_2layertransformer/
  - saved_models/
    - ckp_last.pt  # Modelo pré-treinado
  - logs_*.log     # Logs de treinamento
```

### Verificar Progresso

```python
# Ver logs
tail -f experiments_logs/.../logs_*.log

# Verificar loss
grep "Train Loss" experiments_logs/.../logs_*.log
```

---

## Fine-tuning TFC

### Objetivo

Ajustar modelo pré-treinado para tarefa específica com labels.

### Pré-requisito

Modelo pré-treinado deve existir em:
```
experiments_logs/{pretrain}_2_{target}/run1/pre_train_seed_{seed}_2layertransformer/saved_models/ckp_last.pt
```

### Comando

```bash
python main.py \
    --pretrain_dataset ActBeCalf \
    --target_dataset ActBeCalf \
    --training_mode fine_tune_test \
    --run_description run1 \
    --seed 42
```

### Processo

1. **Carregar modelo pré-treinado**: `TFC_model.load_state_dict(...)`
2. **Adicionar classifier**: `target_classifier` (novo, não pré-treinado)
3. **Treinar ambos**: Modelo + Classifier
4. **Loss**: `loss_p + l_TF + 0.1 * (loss_t + loss_f)`
   - `loss_p`: Cross-entropy supervisionada
   - `l_TF`: Contraste cross-domain (menor peso)
   - `loss_t + loss_f`: Contraste temporal/frequência (peso muito menor)

### Métricas

O treinamento calcula:
- **Accuracy**
- **Precision** (macro)
- **Recall** (macro)
- **F1** (macro)
- **AUROC** (macro)
- **AUPRC** (macro)

### Saída

```
experiments_logs/ActBeCalf_2_ActBeCalf/run1/fine_tune_test_seed_42_2layertransformer/
  - logs_*.log
  - Melhor modelo salvo em: experiments_logs/finetunemodel/
```

---

## Treinamento SimCLR

### Pré-processamento

```bash
python preprocess_actbecalf_simclr.py \
    --csv_path data/actbecalf.csv \
    --output_dir datasets/ActBeCalf_simclr \
    --window_size 100
```

### Treinamento

```python
import tensorflow as tf
import numpy as np
import simclr_models
import simclr_utitlities
import transformations

# Carregar dados
X_train = np.load('datasets/ActBeCalf_simclr/train_x.npy')
y_train = np.load('datasets/ActBeCalf_simclr/train_y.npy')

# Definir transformações
transform_funcs = [
    transformations.scaling_transform_vectorized,
    transformations.negate_transform_vectorized
]
transformation_function = simclr_utitlities.generate_composite_transform_function_simple(transform_funcs)

# Criar modelo
input_shape = (100, 3)  # (window_size, channels)
base_model = simclr_models.create_base_model(input_shape)
simclr_model = simclr_models.attach_simclr_head(base_model)

# Optimizer
optimizer = tf.keras.optimizers.SGD(learning_rate=0.1)

# Treinar
trained_model = simclr_utitlities.simclr_train_model(
    simclr_model,
    X_train,
    optimizer,
    batch_size=256,
    transformation_function=transformation_function,
    temperature=0.1,
    epochs=5
)

# Salvar
trained_model.save('simclr_model.hdf5')
```

### Fine-tuning

```python
# Criar classificador linear
linear_model = simclr_models.create_linear_model_from_base_model(
    base_model,
    output_shape=21,  # num_classes
    intermediate_layer=7
)

# Treinar
linear_model.fit(X_train, y_train, epochs=20, validation_data=(X_val, y_val))
```

---

## Treinamento PatchTST

### Pré-processamento

```bash
# 1. Processar para TFC (criar janelas)
python preprocess_actbecalf_tfc.py ... --output_dir datasets/ActBeCalf

# 2. Converter para patches
python preprocess_actbecalf_patchtst.py \
    --input_dir datasets/ActBeCalf \
    --output_dir datasets/ActBeCalf_patchtst \
    --patch_len 12 \
    --stride 12
```

### Pré-treinamento (Self-supervised)

```bash
cd PatchTST/PatchTST_self_supervised

python patchtst_pretrain.py \
    --dset_pretrain etth1 \
    --context_points 100 \
    --patch_len 12 \
    --stride 12 \
    --mask_ratio 0.4 \
    --n_epochs_pretrain 10 \
    --lr 1e-4
```

### Fine-tuning (Supervised)

```python
# Carregar modelo pré-treinado
pretrained_model = torch.load('saved_models/.../patchtst_pretrained.pt')

# Adicionar head de classificação
classifier = nn.Linear(d_model, num_classes)
model = nn.Sequential(pretrained_model.encoder, classifier)

# Treinar
optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)
for epoch in range(20):
    for batch in train_loader:
        patches, labels = batch
        output = model(patches)
        loss = nn.CrossEntropyLoss()(output, labels)
        loss.backward()
        optimizer.step()
```

---

## Treinamento TFC_PatchTST

### Modificar Modelo

No `main.py`, substituir:

```python
# Original
from model import TFC
TFC_model = TFC(configs).to(device)

# PatchTST
from model_patchtst import TFC_PatchTST
TFC_model = TFC_PatchTST(configs).to(device)
```

### Adicionar Configurações PatchTST

No arquivo de configuração:

```python
class Config(object):
    def __init__(self):
        # ... configurações TFC existentes ...

        # PatchTST específico
        self.patch_len = 12
        self.patch_stride = 12
        self.n_layers_patchtst = 3
        self.d_model_patchtst = 128
        self.n_heads_patchtst = 16
        self.d_ff_patchtst = 512
```

### Treinar

Mesmo processo do TFC padrão:

```bash
# Pré-treinamento
python main.py --training_mode pre_train ...

# Fine-tuning
python main.py --training_mode fine_tune_test ...
```

---

## Monitoramento

### Logs

**Localização**: `experiments_logs/{experiment}/run1/{mode}_seed_{seed}_2layertransformer/logs_*.log`

**Conteúdo**:
- Loss por época
- Métricas (fine-tuning)
- Tempo de treinamento

### TensorBoard (se implementado)

```bash
tensorboard --logdir experiments_logs/
```

### Verificar Modelo Salvo

```python
import torch

# Carregar checkpoint
checkpoint = torch.load('saved_models/ckp_last.pt')
model_state = checkpoint['model_state_dict']

# Verificar keys
print(model_state.keys())

# Carregar em modelo
model = TFC(configs)
model.load_state_dict(model_state)
```

---

## Troubleshooting

### Erro: "CUDA out of memory"

**Solução**:
```python
# Reduzir batch size
configs.batch_size = 64
configs.target_batch_size = 32

# Ou reduzir TSlength_aligned
configs.TSlength_aligned = 50
```

### Loss não diminui

**Possíveis causas**:
1. Learning rate muito alto → Reduzir `lr`
2. Temperature muito baixa → Aumentar `temperature`
3. Augmentations muito fortes → Reduzir `jitter_ratio`
4. Batch size muito pequeno → Aumentar `batch_size`

### Overfitting (fine-tuning)

**Solução**:
```python
# Aumentar dropout
configs.dropout = 0.5

# Reduzir learning rate
configs.lr = 1e-4

# Early stopping
# (implementar callback)
```

### Underfitting

**Solução**:
```python
# Reduzir dropout
configs.dropout = 0.2

# Aumentar learning rate
configs.lr = 5e-4

# Mais épocas
configs.num_epoch = 60
```

### Labels fora do range

**Solução**:
```python
# Verificar e remapear labels
labels = torch.load('train.pt')['labels']
print(f"Min: {labels.min()}, Max: {labels.max()}")
print(f"Unique: {torch.unique(labels)}")

# Se necessário, remapear para começar em 0
```

---

## Checklist de Treinamento

Antes de começar:

- [ ] Dados pré-processados e validados
- [ ] Configuração criada e ajustada
- [ ] GPU disponível (se usar CUDA)
- [ ] Espaço em disco suficiente
- [ ] Caminhos corretos no código

Durante o treinamento:

- [ ] Monitorar loss (deve diminuir)
- [ ] Verificar uso de GPU/memória
- [ ] Salvar checkpoints regularmente
- [ ] Validar modelo periodicamente

Após o treinamento:

- [ ] Verificar métricas finais
- [ ] Salvar melhor modelo
- [ ] Documentar resultados
- [ ] Comparar com baseline

---

## Próximos Passos

- 📖 [Configurações](09_configuracoes.md) - Ajustar parâmetros
- 📖 [Adaptação para Novo Dataset](08_adaptacao_dataset.md) - Adaptar para seu dataset
- 📖 [Implementação TFC](05_tfc_implementacao.md) - Entender detalhes técnicos

---

[← Voltar ao Índice](README.md) | [Anterior: Configurações](09_configuracoes.md)
