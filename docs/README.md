# Documentação Completa: TFC, SimCLR e PatchTST

## 📚 Índice de Documentação

Esta documentação fornece um guia completo sobre os modelos TFC (Time-Frequency Contrastive), SimCLR e PatchTST, incluindo implementação, adaptação para novos datasets e detalhes técnicos.

### 🎯 Navegação Rápida

1. **[Visão Geral dos Modelos](01_visao_geral.md)** - Introdução aos três modelos e suas diferenças
2. **[Formato de Dados](02_formato_dados.md)** - Formato esperado por cada modelo e conversões
3. **[Pré-processamento de Dados](03_preprocessamento.md)** - Pipeline completo de processamento
4. **[Estratégias de Janelamento](04_janelamento.md)** - Diferentes métodos de criar janelas temporais
5. **[Implementação TFC](05_tfc_implementacao.md)** - Arquitetura, loss functions e detalhes técnicos
6. **[Implementação SimCLR](06_simclr_implementacao.md)** - Arquitetura e adaptação para séries temporais
7. **[Implementação PatchTST](07_patchtst_implementacao.md)** - Patch-based Transformer e integração com TFC
8. **[Adaptação para Novo Dataset](08_adaptacao_dataset.md)** - Guia passo-a-passo para ActBeCalf
9. **[Configurações](09_configuracoes.md)** - Parâmetros importantes e como ajustá-los
10. **[Treinamento](10_treinamento.md)** - Como treinar cada modelo e suas variações

---

## 🚀 Início Rápido

### Para entender os modelos:
1. Comece com [Visão Geral](01_visao_geral.md)
2. Leia [Formato de Dados](02_formato_dados.md) para entender o que cada modelo espera
3. Explore a [Implementação](05_tfc_implementacao.md) do modelo de interesse

### Para adaptar seu dataset:
1. Leia [Formato de Dados](02_formato_dados.md)
2. Siga o [Guia de Adaptação](08_adaptacao_dataset.md)
3. Consulte [Estratégias de Janelamento](04_janelamento.md) para escolher a melhor abordagem

### Para treinar:
1. Configure os parâmetros em [Configurações](09_configuracoes.md)
2. Siga o guia de [Treinamento](10_treinamento.md)

---

## 📖 Estrutura da Documentação

Cada documento é autocontido mas interconectado. Use os links para navegar entre seções relacionadas.

**Nota**: Esta documentação foi criada especificamente para ajudar na adaptação do dataset ActBeCalf, mas os conceitos são genéricos e aplicáveis a qualquer dataset de séries temporais multivariadas.

---

## 🔗 Links Úteis

- [Repositório TFC Original](https://github.com/emadeldeen24/TFC-pretraining)
- [Repositório PatchTST](https://github.com/yuqinie98/PatchTST)
- [Paper TFC](https://arxiv.org/abs/2206.08496)
- [Paper PatchTST](https://arxiv.org/abs/2211.14730)

---

**Última atualização**: 2024
