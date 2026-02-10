"""
Módulo de utilidades para janelamento e particionamento em patches.
Implementa diferentes estratégias de janelamento para séries temporais de acelerômetro.
"""

import numpy as np
import scipy.stats
from typing import Tuple, Optional


def create_non_overlapping_windows(data: np.ndarray, labels: np.ndarray, window_size: int = 100) -> Tuple[np.ndarray, np.ndarray]:
    """
    Cria janelas sem overlap.

    Args:
        data: array shape (N, 3) - N amostras, 3 canais (X, Y, Z)
        labels: array shape (N,) - labels correspondentes
        window_size: tamanho da janela em amostras (100 = 4 segundos a 25Hz)

    Returns:
        windows: array shape (num_windows, window_size, 3)
        window_labels: array shape (num_windows,)
    """
    num_windows = len(data) // window_size
    windows = []
    window_labels = []

    for i in range(num_windows):
        start_idx = i * window_size
        end_idx = start_idx + window_size
        window = data[start_idx:end_idx]  # Shape: (window_size, 3)
        windows.append(window)
        # Label da janela = moda dos labels dentro da janela
        window_labels.append(scipy.stats.mode(labels[start_idx:end_idx], keepdims=True)[0][0])

    return np.array(windows), np.array(window_labels)


def create_overlapping_windows(data: np.ndarray, labels: np.ndarray, window_size: int = 100, stride: int = 50) -> Tuple[np.ndarray, np.ndarray]:
    """
    Cria janelas com overlap.

    Args:
        data: array shape (N, 3)
        labels: array shape (N,)
        window_size: tamanho da janela (100 amostras = 4 segundos)
        stride: passo entre janelas (50 = 50% overlap)

    Returns:
        windows: array shape (num_windows, window_size, 3)
        window_labels: array shape (num_windows,)
    """
    windows = []
    window_labels = []

    i = 0
    while i + window_size <= len(data):
        window = data[i:i+window_size]  # Shape: (window_size, 3)
        windows.append(window)
        # Label = moda dos labels na janela
        window_labels.append(scipy.stats.mode(labels[i:i+window_size], keepdims=True)[0][0])
        i += stride

    return np.array(windows), np.array(window_labels)


def create_pure_windows(data: np.ndarray, labels: np.ndarray, window_size: int = 100) -> Tuple[np.ndarray, np.ndarray]:
    """
    Cria janelas garantindo que todos os pontos dentro da janela
    pertencem à mesma classe (pureza 100%).

    Args:
        data: array shape (N, 3)
        labels: array shape (N,)
        window_size: tamanho da janela

    Returns:
        windows: array shape (num_windows, window_size, 3)
        window_labels: array shape (num_windows,)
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
            i += window_size  # Avançar pelo tamanho completo da janela
        else:
            # Janela não pura: avançar 1 amostra e tentar novamente
            i += 1

    return np.array(windows), np.array(window_labels)


def create_pure_windows_threshold(data: np.ndarray, labels: np.ndarray,
                                  window_size: int = 100, purity_threshold: float = 0.95) -> Tuple[np.ndarray, np.ndarray]:
    """
    Cria janelas com threshold de pureza (ex: 95% dos pontos devem ter o mesmo label).

    Args:
        data: array shape (N, 3)
        labels: array shape (N,)
        window_size: tamanho da janela
        purity_threshold: threshold de pureza (0.95 = 95%)

    Returns:
        windows: array shape (num_windows, window_size, 3)
        window_labels: array shape (num_windows,)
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


def create_patches_with_padding(sequence: np.ndarray, patch_len: int, stride: int) -> Tuple[np.ndarray, int]:
    """
    Particiona uma sequência em patches com padding simétrico.

    Baseado no PatchTST: "symmetric padding is applied by replicating
    the last value k times such that the padded sequence accommodates
    an integer number of patches"

    Args:
        sequence: array shape (T, C) - T timesteps, C canais
        patch_len: tamanho de cada patch (ex: 12)
        stride: passo entre patches (ex: 12 para não-overlap, ou menor para overlap)

    Returns:
        patches: array shape (num_patches, patch_len, C)
        padding_applied: quantidade de padding aplicado
    """
    T, C = sequence.shape

    # Calcular número de patches sem padding
    num_patches_no_padding = (T - patch_len) // stride + 1

    # Calcular comprimento necessário para número inteiro de patches
    required_length = (num_patches_no_padding - 1) * stride + patch_len

    # Calcular padding necessário
    padding_needed = max(0, required_length - T)

    # Aplicar padding simétrico (replicar último valor)
    if padding_needed > 0:
        last_value = sequence[-1:]  # Shape: (1, C)
        padding = np.repeat(last_value, padding_needed, axis=0)  # Shape: (padding_needed, C)
        padded_sequence = np.concatenate([sequence, padding], axis=0)
    else:
        padded_sequence = sequence

    # Criar patches
    patches = []
    i = 0
    while i + patch_len <= len(padded_sequence):
        patch = padded_sequence[i:i+patch_len]  # Shape: (patch_len, C)
        patches.append(patch)
        i += stride

    return np.array(patches), padding_needed
