#!/bin/bash

# Script para servir a documentação com MkDocs

echo "🚀 Iniciando servidor MkDocs..."
echo ""
echo "Acesse: http://127.0.0.1:8000"
echo "Pressione Ctrl+C para parar"
echo ""

# Verificar se mkdocs está instalado
if ! command -v mkdocs &> /dev/null; then
    echo "❌ MkDocs não encontrado!"
    echo ""
    echo "Instale com:"
    echo "  pip install -r docs/requirements-docs.txt"
    exit 1
fi

# Ir para o diretório raiz onde está o mkdocs.yml
cd "$(dirname "$0")/.." || exit

# Executar servidor
mkdocs serve
