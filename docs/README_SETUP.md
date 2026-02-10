# Como Visualizar a Documentação no Navegador

## Opção 1: MkDocs (Recomendado)

### Instalação

```bash
cd TFC-pretraining/docs

# Criar ambiente virtual (opcional, mas recomendado)
python -m venv venv
source venv/bin/activate  # Linux/Mac
# ou
venv\Scripts\activate  # Windows

# Instalar dependências
pip install -r requirements-docs.txt
```

### Executar Servidor Local

```bash
# No diretório docs/
mkdocs serve
```

Acesse: http://127.0.0.1:8000

### Gerar Site Estático

```bash
mkdocs build
```

Isso cria uma pasta `site/` com o site estático que pode ser servido em qualquer servidor web.

### Deploy (Opcional)

```bash
# Para GitHub Pages
mkdocs gh-deploy
```

---

## Opção 2: Docsify (Mais Simples, Sem Build)

### Instalação

```bash
npm install -g docsify-cli
```

### Executar

```bash
cd TFC-pretraining/docs
docsify serve .
```

Acesse: http://localhost:3000

### Configuração Docsify

Crie um arquivo `index.html` na pasta docs/:

```html
<!DOCTYPE html>
<html lang="pt-BR">
<head>
  <meta charset="UTF-8">
  <title>Documentação TFC, SimCLR e PatchTST</title>
  <meta http-equiv="X-UA-Compatible" content="IE=edge,chrome=1" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0">
  <link rel="stylesheet" href="//cdn.jsdelivr.net/npm/docsify@4/lib/themes/vue.css">
</head>
<body>
  <div id="app"></div>
  <script>
    window.$docsify = {
      name: 'Documentação TFC',
      repo: '',
      loadSidebar: true,
      subMaxLevel: 2,
      homepage: 'README.md'
    }
  </script>
  <script src="//cdn.jsdelivr.net/npm/docsify@4"></script>
</body>
</html>
```

E crie `_sidebar.md`:

```markdown
* [Início](README.md)
* [Visão Geral](01_visao_geral.md)
* [Formato de Dados](02_formato_dados.md)
* [Pré-processamento](03_preprocessamento.md)
* [Janelamento](04_janelamento.md)
* [Implementações](05_tfc_implementacao.md)
  * [TFC](05_tfc_implementacao.md)
  * [SimCLR](06_simclr_implementacao.md)
  * [PatchTST](07_patchtst_implementacao.md)
* [Adaptação](08_adaptacao_dataset.md)
* [Configurações](09_configuracoes.md)
* [Treinamento](10_treinamento.md)
```

---

## Opção 3: Visual Studio Code

Se você usa VS Code, pode instalar a extensão **Markdown Preview Enhanced**:

1. Abra VS Code
2. Instale a extensão "Markdown Preview Enhanced"
3. Abra qualquer arquivo `.md`
4. Clique com botão direito → "Markdown Preview Enhanced: Open Preview to the Side"

---

## Comparação

| Opção | Complexidade | Navegação | Busca | Deploy |
|-------|--------------|-----------|-------|--------|
| **MkDocs** | Média | ✅ Excelente | ✅ Sim | ✅ Fácil |
| **Docsify** | Baixa | ✅ Boa | ✅ Sim | ✅ Fácil |
| **VS Code** | Muito Baixa | ❌ Manual | ❌ Não | ❌ Não |

**Recomendação**: Use **MkDocs** para a melhor experiência, ou **Docsify** se quiser algo mais simples sem build.
