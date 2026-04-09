"""
Script de pré-processamento para converter ActBeCalf para formato TFC.

Uso:
    python preprocess_actbecalf_tfc.py --csv_path data/actbecalf.csv --output_dir ../../datasets/ActBeCalf --window_size 100 --strategy pure
"""

import pandas as pd
import numpy as np
import torch
import os
import argparse
from sklearn.model_selection import train_test_split
import sys

# Adicionar diretório pai ao path para importar windowing_utils
sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from windowing_utils import (
    create_non_overlapping_windows,
    create_overlapping_windows,
    create_pure_windows,
    create_pure_windows_threshold
)


def convert_to_tfc_format(windows: np.ndarray, labels: np.ndarray) -> dict:
    """
    Converte janelas para formato TFC (.pt).

    TFC espera: (N, C, T) onde:
    - N = número de amostras
    - C = número de canais (3 para X, Y, Z)
    - T = comprimento temporal

    Args:
        windows: array shape (N, T, C) - janelas criadas
        labels: array shape (N,)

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


def preprocess_actbecalf_tfc(csv_path: str, output_dir: str, window_size: int = 100,
                            windowing_strategy: str = 'pure', overlap: float = 0.5,
                            purity_threshold: float = 0.95, normalize: bool = True):
    """
    Pré-processa ActBeCalf para formato TFC.

    Args:
        csv_path: caminho para CSV com colunas x, y, z, label
        output_dir: diretório de saída
        window_size: tamanho da janela em amostras (100 = 4 segundos a 25Hz)
        windowing_strategy: 'non_overlap', 'overlap', 'pure', 'pure_threshold'
        overlap: fração de overlap (0.5 = 50%)
        purity_threshold: threshold de pureza para 'pure_threshold' (0.95 = 95%)
        normalize: se True, aplica normalização Z-score por canal
    """
    print(f"Lendo dados de {csv_path}...")
    # 1. Ler dados
    df = pd.read_csv(csv_path)

    # Verificar colunas necessárias
    required_cols = ['x', 'y', 'z']
    if not all(col in df.columns for col in required_cols):
        raise ValueError(f"CSV deve conter colunas: {required_cols}")

    data = df[['x', 'y', 'z']].values

    # Verificar se há labels
    if 'label' in df.columns:
        labels = df['label'].values
        has_labels = True
    else:
        print("Aviso: Coluna 'label' não encontrada. Usando labels dummy.")
        labels = np.zeros(len(data), dtype=int)
        has_labels = False

    print(f"Dados carregados: {len(data)} amostras, shape: {data.shape}")

    # 2. Normalização (Z-normalização por canal)
    if normalize:
        print("Aplicando normalização Z-score por canal...")
        for i in range(3):
            mean = data[:, i].mean()
            std = data[:, i].std()
            if std > 1e-8:
                data[:, i] = (data[:, i] - mean) / std
            else:
                print(f"Aviso: Canal {i} tem desvio padrão muito baixo, pulando normalização.")

    # 3. Criar janelas conforme estratégia
    print(f"Criando janelas com estratégia: {windowing_strategy}...")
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
    else:
        raise ValueError(f"Estratégia desconhecida: {windowing_strategy}")

    print(f"Janelas criadas: {len(windows)} janelas de shape {windows.shape}")

    # 4. Split train/val/test apenas se houver labels
    if has_labels and len(np.unique(window_labels)) > 1:
        print("Dividindo em train/val/test...")
        X_train, X_temp, y_train, y_temp = train_test_split(
            windows, window_labels, test_size=0.3, random_state=42, stratify=window_labels)
        X_val, X_test, y_val, y_test = train_test_split(
            X_temp, y_temp, test_size=0.5, random_state=42, stratify=y_temp)
    else:
        print("Aviso: Usando split simples (sem estratificação)...")
        X_train, X_temp, y_train, y_temp = train_test_split(
            windows, window_labels, test_size=0.3, random_state=42)
        X_val, X_test, y_val, y_test = train_test_split(
            X_temp, y_temp, test_size=0.5, random_state=42)

    # 5. Converter para formato TFC
    print("Convertendo para formato TFC...")
    train_dict = convert_to_tfc_format(X_train, y_train)
    val_dict = convert_to_tfc_format(X_val, y_val)
    test_dict = convert_to_tfc_format(X_test, y_test)

    # 6. Criar diretório de saída
    os.makedirs(output_dir, exist_ok=True)

    # 7. Salvar
    train_path = os.path.join(output_dir, "train.pt")
    val_path = os.path.join(output_dir, "val.pt")
    test_path = os.path.join(output_dir, "test.pt")

    torch.save(train_dict, train_path)
    torch.save(val_dict, val_path)
    torch.save(test_dict, test_path)

    print(f"\nProcessamento concluído!")
    print(f"  Train: {len(X_train)} amostras")
    print(f"  Val:   {len(X_val)} amostras")
    print(f"  Test:  {len(X_test)} amostras")
    print(f"\nArquivos salvos em: {output_dir}")
    print(f"  - {train_path}")
    print(f"  - {val_path}")
    print(f"  - {test_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Pré-processa ActBeCalf para formato TFC')
    parser.add_argument('--csv_path', type=str, required=True,
                        help='Caminho para arquivo CSV com colunas x, y, z, label')
    parser.add_argument('--output_dir', type=str, required=True,
                        help='Diretório de saída para arquivos .pt')
    parser.add_argument('--window_size', type=int, default=100,
                        help='Tamanho da janela em amostras (100 = 4 segundos a 25Hz)')
    parser.add_argument('--strategy', type=str, default='pure',
                        choices=['non_overlap', 'overlap', 'pure', 'pure_threshold'],
                        help='Estratégia de janelamento')
    parser.add_argument('--overlap', type=float, default=0.5,
                        help='Fração de overlap (0.5 = 50%%)')
    parser.add_argument('--purity_threshold', type=float, default=0.95,
                        help='Threshold de pureza para pure_threshold (0.95 = 95%%)')
    parser.add_argument('--no_normalize', action='store_true',
                        help='Desabilitar normalização Z-score')

    args = parser.parse_args()

    preprocess_actbecalf_tfc(
        csv_path=args.csv_path,
        output_dir=args.output_dir,
        window_size=args.window_size,
        windowing_strategy=args.strategy,
        overlap=args.overlap,
        purity_threshold=args.purity_threshold,
        normalize=not args.no_normalize
    )
