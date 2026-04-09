"""
Modelo TFC_PatchTST: Integração do encoder PatchTST com TFC.

Substitui o encoder Transformer temporal do TFC pelo encoder PatchTST,
mantendo a estrutura de contraste temporal e frequência do TFC.
"""

from torch import nn
import torch
from torch.nn import TransformerEncoder, TransformerEncoderLayer

# Nota: Para usar este modelo, é necessário ter o PatchTST instalado
# e importar PatchTSTEncoder do módulo apropriado
# from src.models.patchTST import PatchTSTEncoder


class TFC_PatchTST(nn.Module):
    """
    TFC com encoder PatchTST para domínio temporal.

    Arquitetura:
    - Encoder Temporal: PatchTST (substitui TransformerEncoder original)
    - Encoder Frequência: Mantém FFT + TransformerEncoder original
    - Loss: Mantém Context_Cont + TC do TFC
    """
    def __init__(self, configs):
        super(TFC_PatchTST, self).__init__()

        # Calcular número de patches
        patch_len = configs.patch_len  # ex: 12
        stride = configs.patch_stride  # ex: 12
        self.patch_len = patch_len
        self.stride = stride
        num_patch = (configs.TSlength_aligned - patch_len) // stride + 1
        self.num_patch = num_patch

        # Encoder temporal: PatchTST
        # Nota: Requer importação do PatchTSTEncoder
        # try:
        #     from src.models.patchTST import PatchTSTEncoder
        #     self.patchtst_encoder_t = PatchTSTEncoder(
        #         c_in=configs.input_channels,
        #         num_patch=num_patch,
        #         patch_len=patch_len,
        #         n_layers=configs.n_layers_patchtst,
        #         d_model=configs.d_model_patchtst,
        #         n_heads=configs.n_heads_patchtst,
        #         shared_embedding=True,
        #         d_ff=configs.d_ff_patchtst,
        #         dropout=configs.dropout
        #     )
        # except ImportError:
        #     raise ImportError("PatchTSTEncoder não encontrado. Certifique-se de que o PatchTST está instalado.")

        # Por enquanto, vamos criar uma estrutura placeholder
        # que pode ser substituída quando o PatchTST estiver disponível
        print(f"TFC_PatchTST: num_patch={num_patch}, patch_len={patch_len}, stride={stride}")
        print("Nota: Para usar PatchTSTEncoder, descomente as linhas de importação acima.")

        # Placeholder: usar TransformerEncoder original como fallback
        # Substitua por PatchTSTEncoder quando disponível
        encoder_layers_t = TransformerEncoderLayer(
            configs.TSlength_aligned,
            dim_feedforward=2*configs.TSlength_aligned,
            nhead=2
        )
        self.transformer_encoder_t = TransformerEncoder(encoder_layers_t, 2)

        # Projector temporal
        # Dimensão de entrada depende do PatchTST: d_model * num_patch * n_vars
        # Para fallback: TSlength_aligned
        patchtst_output_dim = configs.d_model_patchtst * num_patch * configs.input_channels
        self.projector_t = nn.Sequential(
            nn.Linear(patchtst_output_dim, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(),
            nn.Linear(256, 128)
        )

        # Encoder frequência: Mantém original do TFC
        encoder_layers_f = TransformerEncoderLayer(
            configs.TSlength_aligned,
            dim_feedforward=2*configs.TSlength_aligned,
            nhead=2
        )
        self.transformer_encoder_f = TransformerEncoder(encoder_layers_f, 2)

        # Projector frequência
        self.projector_f = nn.Sequential(
            nn.Linear(configs.TSlength_aligned, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(),
            nn.Linear(256, 128)
        )

    def _create_patches(self, x, patch_len, stride):
        """
        Cria patches de uma sequência.

        Args:
            x: tensor shape (bs, C, T)
            patch_len: tamanho do patch
            stride: passo entre patches

        Returns:
            patches: tensor shape (bs, num_patch, C, patch_len)
        """
        bs, C, T = x.shape
        patches = []
        for i in range(0, T - patch_len + 1, stride):
            patch = x[:, :, i:i+patch_len]  # (bs, C, patch_len)
            patches.append(patch)
        # Formato: (bs, num_patch, C, patch_len)
        if len(patches) > 0:
            return torch.stack(patches, dim=1)
        else:
            # Se não houver patches suficientes, retornar tensor vazio
            return torch.empty(bs, 0, C, patch_len, device=x.device)

    def forward(self, x_in_t, x_in_f):
        """
        Forward pass do TFC_PatchTST.

        Args:
            x_in_t: tensor shape (bs, C, T) - domínio temporal
            x_in_f: tensor shape (bs, C, T) - domínio frequência

        Returns:
            h_time: representação temporal
            z_time: projeção temporal
            h_freq: representação frequência
            z_freq: projeção frequência
        """
        bs, C, T = x_in_t.shape

        # Temporal: converter para formato de patches
        patches = self._create_patches(x_in_t, self.patch_len, self.stride)

        # Se usar PatchTSTEncoder (descomentar quando disponível):
        # h_time = self.patchtst_encoder_t(patches)  # (bs, C, d_model, num_patch)
        # h_time = h_time.reshape(bs, -1)  # Flatten

        # Por enquanto, usar TransformerEncoder como fallback
        # Converter patches para formato adequado
        # patches: (bs, num_patch, C, patch_len)
        # Para Transformer: precisamos (bs, seq_len, d_model)
        # Vamos usar uma abordagem simplificada: flatten dos patches
        if patches.shape[1] > 0:
            # Flatten patches: (bs, num_patch, C * patch_len)
            patches_flat = patches.reshape(bs, patches.shape[1], -1)
            # Usar TransformerEncoder (temporário até PatchTST estar disponível)
            h_time = self.transformer_encoder_t(patches_flat)  # (bs, num_patch, C*patch_len)
            h_time = h_time.reshape(bs, -1)  # Flatten: (bs, num_patch * C * patch_len)
        else:
            # Fallback se não houver patches
            h_time = x_in_t.reshape(bs, -1)

        # Projector temporal
        z_time = self.projector_t(h_time)

        # Frequência: mantém original
        f = self.transformer_encoder_f(x_in_f)
        h_freq = f.reshape(f.shape[0], -1)
        z_freq = self.projector_f(h_freq)

        return h_time, z_time, h_freq, z_freq


"""Downstream classifier apenas usado em fine-tuning"""
class target_classifier(nn.Module):
    def __init__(self, configs):
        super(target_classifier, self).__init__()
        self.logits = nn.Linear(2*128, 64)
        self.logits_simple = nn.Linear(64, configs.num_classes_target)

    def forward(self, emb):
        emb_flat = emb.reshape(emb.shape[0], -1)
        emb = torch.sigmoid(self.logits(emb_flat))
        pred = self.logits_simple(emb)
        return pred
