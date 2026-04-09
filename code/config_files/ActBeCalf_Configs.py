"""
Configurações para dataset ActBeCalf.

ActBeCalf: Accelerometer-based multivariate time-series dataset for calf behavior classification
- Taxa de amostragem: 25 Hz
- Canais: 3 (X, Y, Z)
- Janela padrão: 100 amostras (4 segundos)
- Classes: 21 comportamentos
"""


class Config(object):
    def __init__(self):
        # model configs
        self.input_channels = 3  # X, Y, Z
        self.increased_dim = 1
        self.final_out_channels = 128
        self.num_classes = 21  # Número de comportamentos no ActBeCalf
        self.num_classes_target = 21  # Para fine-tuning no mesmo dataset
        self.dropout = 0.35

        self.kernel_size = 8
        self.stride = 1
        self.features_len = 18
        self.features_len_f = self.features_len

        # TSlength_aligned: 100 amostras = 4 segundos a 25 Hz
        self.TSlength_aligned = 100

        self.CNNoutput_channel = 10

        # training configs
        self.num_epoch = 40

        # optimizer parameters
        self.optimizer = 'adam'
        self.beta1 = 0.9
        self.beta2 = 0.99
        self.lr = 3e-4
        self.lr_f = self.lr

        # data parameters
        self.drop_last = True
        self.batch_size = 128
        self.target_batch_size = 60  # Tamanho do batch para fine-tuning

        self.Context_Cont = Context_Cont_configs()
        self.TC = TC()
        self.augmentation = augmentations()

        # PatchTST específico (para integração PatchTST + TFC)
        self.patch_len = 12
        self.patch_stride = 12
        self.n_layers_patchtst = 3
        self.d_model_patchtst = 128
        self.n_heads_patchtst = 16
        self.d_ff_patchtst = 512


class augmentations(object):
    def __init__(self):
        # Parâmetros de augmentação para acelerômetro
        self.jitter_scale_ratio = 1.1
        self.jitter_ratio = 0.8
        self.max_seg = 8


class Context_Cont_configs(object):
    def __init__(self):
        self.temperature = 0.2
        self.use_cosine_similarity = True


class TC(object):
    def __init__(self):
        self.hidden_dim = 100
        self.timesteps = 6
