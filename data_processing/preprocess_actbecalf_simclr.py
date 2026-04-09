"""
Script de pré-processamento para converter ActBeCalf para formato SimCLR.

Converte arquivos .pt do TFC para formato .npy do SimCLR.

Uso:
    python preprocess_actbecalf_simclr.py --input_dir ../../datasets/ActBeCalf --output_dir code/baselines/SimCLR/ActBeCalf --n_classes 21
"""

import torch
import numpy as np
import os
import argparse
import sys


def scatter_numpy(self, dim, index, src):
    """
    Writes all values from the Tensor src into self at the indices specified in the index Tensor.

    :param dim: The axis along which to index
    :param index: The indices of elements to scatter
    :param src: The source element(s) to scatter
    :return: self
    """
    if index.dtype != np.dtype('int_'):
        raise TypeError("The values of index must be integers")
    if self.ndim != index.ndim:
        raise ValueError("Index should have the same number of dimensions as output")
    if dim >= self.ndim or dim < -self.ndim:
        raise IndexError("dim is out of range")
    if dim < 0:
        dim = self.ndim + dim
    idx_xsection_shape = index.shape[:dim] + index.shape[dim + 1:]
    self_xsection_shape = self.shape[:dim] + self.shape[dim + 1:]
    if idx_xsection_shape != self_xsection_shape:
        raise ValueError("Except for dimension " + str(dim) +
                         ", all dimensions of index and output should be the same size")
    if (index >= self.shape[dim]).any() or (index < 0).any():
        raise IndexError("The values of index must be between 0 and (self.shape[dim] -1)")

    def make_slice(arr, dim, i):
        slc = [slice(None)] * arr.ndim
        slc[dim] = i
        return slc

    idx = [[*np.indices(idx_xsection_shape).reshape(index.ndim - 1, -1),
            index[make_slice(index, dim, i)].reshape(1, -1)[0]] for i in range(index.shape[dim])]
    idx = list(np.concatenate(idx, axis=1))
    idx.insert(dim, idx.pop())

    if not np.isscalar(src):
        if index.shape[dim] > src.shape[dim]:
            raise IndexError("Dimension " + str(dim) + "of index can not be bigger than that of src ")
        src_xsection_shape = src.shape[:dim] + src.shape[dim + 1:]
        if idx_xsection_shape != src_xsection_shape:
            raise ValueError("Except for dimension " +
                             str(dim) + ", all dimensions of index and src should be the same size")
        src_idx = list(idx)
        src_idx.pop(dim)
        src_idx.insert(dim, np.repeat(np.arange(index.shape[dim]), np.prod(idx_xsection_shape)))
        self[idx] = src[src_idx]
    else:
        self[idx] = src

    return self


def convert_tfc_to_simclr(input_dir: str, output_dir: str, n_classes: int):
    """
    Converte arquivos .pt do TFC para formato .npy do SimCLR.

    Args:
        input_dir: Diretório com arquivos train.pt, val.pt, test.pt
        output_dir: Diretório de saída para arquivos .npy
        n_classes: Número de classes para one-hot encoding
    """
    print(f"Convertendo dados de {input_dir} para formato SimCLR...")

    # Criar diretório de saída
    os.makedirs(output_dir, exist_ok=True)

    # Carregar dados
    train_dict = torch.load(os.path.join(input_dir, 'train.pt'))
    val_dict = torch.load(os.path.join(input_dir, 'val.pt'))
    test_dict = torch.load(os.path.join(input_dir, 'test.pt'))

    print(f"Train: {train_dict['samples'].shape}")
    print(f"Val:   {val_dict['samples'].shape}")
    print(f"Test:  {test_dict['samples'].shape}")

    # Converter samples: (N, C, T) -> (N, T, C) para SimCLR
    print("Convertendo samples para formato SimCLR (N, T, C)...")
    train_x = train_dict['samples'].transpose(1, 2).numpy()
    val_x = val_dict['samples'].transpose(1, 2).numpy()
    test_x = test_dict['samples'].transpose(1, 2).numpy()

    # Salvar samples
    np.save(os.path.join(output_dir, 'train_x.npy'), train_x)
    np.save(os.path.join(output_dir, 'val_x.npy'), val_x)
    np.save(os.path.join(output_dir, 'test_x.npy'), test_x)

    print(f"Samples salvos:")
    print(f"  train_x.npy: {train_x.shape}")
    print(f"  val_x.npy:   {val_x.shape}")
    print(f"  test_x.npy:  {test_x.shape}")

    # Converter labels para one-hot encoding
    print(f"Convertendo labels para one-hot encoding ({n_classes} classes)...")

    train_y = np.zeros((len(train_dict['labels']), n_classes))
    val_y = np.zeros((len(val_dict['labels']), n_classes))
    test_y = np.zeros((len(test_dict['labels']), n_classes))

    # Aplicar scatter para criar one-hot
    scatter_numpy(train_y, 1, np.expand_dims(train_dict['labels'].numpy().astype(int), axis=1), 1)
    scatter_numpy(val_y, 1, np.expand_dims(val_dict['labels'].numpy().astype(int), axis=1), 1)
    scatter_numpy(test_y, 1, np.expand_dims(test_dict['labels'].numpy().astype(int), axis=1), 1)

    # Salvar labels
    np.save(os.path.join(output_dir, 'train_y.npy'), train_y)
    np.save(os.path.join(output_dir, 'val_y.npy'), val_y)
    np.save(os.path.join(output_dir, 'test_y.npy'), test_y)

    print(f"Labels salvos:")
    print(f"  train_y.npy: {train_y.shape}")
    print(f"  val_y.npy:   {val_y.shape}")
    print(f"  test_y.npy:  {test_y.shape}")

    print(f"\nConversão concluída! Arquivos salvos em: {output_dir}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Converte ActBeCalf de formato TFC para SimCLR')
    parser.add_argument('--input_dir', type=str, required=True,
                        help='Diretório com arquivos train.pt, val.pt, test.pt')
    parser.add_argument('--output_dir', type=str, required=True,
                        help='Diretório de saída para arquivos .npy')
    parser.add_argument('--n_classes', type=int, required=True,
                        help='Número de classes para one-hot encoding')

    args = parser.parse_args()

    convert_tfc_to_simclr(
        input_dir=args.input_dir,
        output_dir=args.output_dir,
        n_classes=args.n_classes
    )
