"""
Script de pré-processamento para converter ActBeCalf para formato PatchTST.

Cria patches a partir de janelas, aplicando padding simétrico conforme especificação do PatchTST.

Uso:
    python preprocess_actbecalf_patchtst.py --input_dir ../../datasets/ActBeCalf --output_dir datasets/ActBeCalf_patchtst --patch_len 12 --stride 12
"""

import torch
import numpy as np
import os
import argparse
import sys

# Adicionar diretório pai ao path para importar windowing_utils
sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from windowing_utils import create_patches_with_padding


def preprocess_for_patchtst(input_dir: str, output_dir: str, patch_len: int = 12, stride: int = 12):
    """
    Converte janelas do formato TFC para formato de patches do PatchTST.

    Args:
        input_dir: Diretório com arquivos train.pt, val.pt, test.pt
        output_dir: Diretório de saída para arquivos processados
        patch_len: Tamanho de cada patch
        stride: Passo entre patches
    """
    print(f"Processando dados de {input_dir} para formato PatchTST...")
    print(f"Parâmetros: patch_len={patch_len}, stride={stride}")

    # Criar diretório de saída
    os.makedirs(output_dir, exist_ok=True)

    # Carregar dados
    train_dict = torch.load(os.path.join(input_dir, 'train.pt'))
    val_dict = torch.load(os.path.join(input_dir, 'val.pt'))
    test_dict = torch.load(os.path.join(input_dir, 'test.pt'))

    # Converter de (N, C, T) para (N, T, C) para processamento
    train_samples = train_dict['samples'].permute(0, 2, 1).numpy()  # (N, T, C)
    val_samples = val_dict['samples'].permute(0, 2, 1).numpy()
    test_samples = test_dict['samples'].permute(0, 2, 1).numpy()

    print(f"Train: {train_samples.shape}")
    print(f"Val:   {val_samples.shape}")
    print(f"Test:  {test_samples.shape}")

    def process_windows_to_patches(windows, labels):
        """Processa janelas em patches."""
        all_patches = []
        all_patch_labels = []
        total_padding = 0

        for i, window in enumerate(windows):
            # window shape: (T, C)
            patches, padding = create_patches_with_padding(window, patch_len, stride)
            all_patches.append(patches)
            # Cada patch herda o label da janela
            all_patch_labels.extend([labels[i]] * len(patches))
            total_padding += padding

        all_patches = np.concatenate(all_patches, axis=0)
        all_patch_labels = np.array(all_patch_labels)

        return all_patches, all_patch_labels, total_padding

    # Processar cada split
    print("\nProcessando train...")
    train_patches, train_labels, train_padding = process_windows_to_patches(
        train_samples, train_dict['labels'].numpy())

    print("Processando val...")
    val_patches, val_labels, val_padding = process_windows_to_patches(
        val_samples, val_dict['labels'].numpy())

    print("Processando test...")
    test_patches, test_labels, test_padding = process_windows_to_patches(
        test_samples, test_dict['labels'].numpy())

    print(f"\nPatches criados:")
    print(f"  Train: {train_patches.shape} ({len(train_patches)} patches)")
    print(f"  Val:   {val_patches.shape} ({len(val_patches)} patches)")
    print(f"  Test:  {test_patches.shape} ({len(test_patches)} patches)")
    print(f"\nPadding aplicado:")
    print(f"  Train: {train_padding} amostras")
    print(f"  Val:   {val_padding} amostras")
    print(f"  Test:  {test_padding} amostras")

    # Salvar patches e labels
    # Formato: patches (N, patch_len, C), labels (N,)
    train_output = {
        'patches': torch.from_numpy(train_patches).float(),
        'labels': torch.from_numpy(train_labels).long()
    }
    val_output = {
        'patches': torch.from_numpy(val_patches).float(),
        'labels': torch.from_numpy(val_labels).long()
    }
    test_output = {
        'patches': torch.from_numpy(test_patches).float(),
        'labels': torch.from_numpy(test_labels).long()
    }

    torch.save(train_output, os.path.join(output_dir, 'train_patches.pt'))
    torch.save(val_output, os.path.join(output_dir, 'val_patches.pt'))
    torch.save(test_output, os.path.join(output_dir, 'test_patches.pt'))

    print(f"\nProcessamento concluído! Arquivos salvos em: {output_dir}")
    print(f"  - train_patches.pt")
    print(f"  - val_patches.pt")
    print(f"  - test_patches.pt")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Converte ActBeCalf para formato PatchTST')
    parser.add_argument('--input_dir', type=str, required=True,
                        help='Diretório com arquivos train.pt, val.pt, test.pt')
    parser.add_argument('--output_dir', type=str, required=True,
                        help='Diretório de saída para arquivos de patches')
    parser.add_argument('--patch_len', type=int, default=12,
                        help='Tamanho de cada patch')
    parser.add_argument('--stride', type=int, default=12,
                        help='Passo entre patches')

    args = parser.parse_args()

    preprocess_for_patchtst(
        input_dir=args.input_dir,
        output_dir=args.output_dir,
        patch_len=args.patch_len,
        stride=args.stride
    )
