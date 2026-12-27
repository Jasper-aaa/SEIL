import torch
import torchvision
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence


class SpatialSoftmax(nn.Module):
    """
    The spatial softmax layer (https://rll.berkeley.edu/dsae/dsae.pdf)
    """

    def __init__(self, in_c, in_h, in_w, num_kp=None):
        super().__init__()
        self._spatial_conv = nn.Conv2d(in_c, num_kp, kernel_size=1)

        pos_x, pos_y = torch.meshgrid(
            torch.linspace(-1, 1, in_w).float(),
            torch.linspace(-1, 1, in_h).float(),
            indexing='ij',
        )

        pos_x = pos_x.reshape(1, in_w * in_h)
        pos_y = pos_y.reshape(1, in_w * in_h)
        self.register_buffer("pos_x", pos_x)
        self.register_buffer("pos_y", pos_y)

        if num_kp is None:
            self._num_kp = in_c
        else:
            self._num_kp = num_kp

        self._in_c = in_c
        self._in_w = in_w
        self._in_h = in_h

    def forward(self, x):
        assert x.shape[1] == self._in_c
        assert x.shape[2] == self._in_h
        assert x.shape[3] == self._in_w

        h = x
        if self._num_kp != self._in_c:
            h = self._spatial_conv(h)
        h = h.contiguous().view(-1, self._in_h * self._in_w)

        attention = F.softmax(h, dim=-1)
        keypoint_x = (
            (self.pos_x * attention).sum(1, keepdims=True).view(-1, self._num_kp)
        )
        keypoint_y = (
            (self.pos_y * attention).sum(1, keepdims=True).view(-1, self._num_kp)
        )
        keypoints = torch.cat([keypoint_x, keypoint_y], dim=1)
        return keypoints


class SpatialProjection(nn.Module):
    def __init__(self, input_shape, out_dim):
        super().__init__()

        assert (
            len(input_shape) == 3
        ), "[error] spatial projection: input shape is not a 3-tuple"
        in_c, in_h, in_w = input_shape
        num_kp = out_dim // 2
        self.out_dim = out_dim
        self.spatial_softmax = SpatialSoftmax(in_c, in_h, in_w, num_kp=num_kp)
        self.projection = nn.Linear(num_kp * 2, out_dim)

    def forward(self, x):
        out = self.spatial_softmax(x)
        out = self.projection(out)
        return out

    def output_shape(self, input_shape):
        return input_shape[:-3] + (self.out_dim,)


class ResnetEncoder(nn.Module):
    def __init__(self, input_shape, output_size, pretrained=False, freeze=False):
        super().__init__()
        if hasattr(torchvision.models, "ResNet18_Weights"):
            weights = torchvision.models.ResNet18_Weights.DEFAULT if pretrained else None
            backbone = torchvision.models.resnet18(weights=weights)
        else:
            backbone = torchvision.models.resnet18(pretrained=pretrained)
        layers = list(backbone.children())
        # Keep the original module names for strict state_dict loading.
        self.conv0 = None
        if input_shape[0] != 3:
            self.conv0 = nn.Conv2d(input_shape[0], 64, 7, stride=2, padding=3, bias=False)
        start = 0 if self.conv0 is None else 1
        self.resnet18_base = nn.Sequential(*layers[start:4])
        self.block_1, self.block_2 = layers[4]
        self.block_3, self.block_4 = layers[5]
        self.blocks = [self.block_1, self.block_2, self.block_3, self.block_4]
        self.freeze = freeze
        if freeze:
            self.requires_grad_(False)

        # Shape inference must leave pretrained BatchNorm statistics intact.
        self.eval()
        with torch.no_grad():
            shape = self._features(torch.zeros(1, *input_shape)).shape[1:]
        self.projection_layer = SpatialProjection(shape, output_size)
        self.train()

    def train(self, mode=True):
        super().train(mode)
        if self.freeze:
            for module in [self.resnet18_base, *self.blocks]:
                module.eval()
        return self

    def _features(self, x):
        if self.conv0 is not None:
            x = self.conv0(x)
        x = self.resnet18_base(x)
        for block in self.blocks:
            x = block(x)
        return x

    def forward(self, x):
        return self.projection_layer(self._features(x))


class Seq2SeqEncoder(nn.Module):
    def __init__(self, input_dim, embedding_dim, hidden_dim, n_layers, dropout,
                 img_shape=None, pretrain_img_encoder=False, freeze_img_encoder=True):
        super().__init__()
        self.embedding = nn.Linear(input_dim, embedding_dim)
        self.img_encoder = None
        if img_shape is not None:
            self.img_encoder = ResnetEncoder(
                img_shape, embedding_dim,
                pretrained=pretrain_img_encoder, freeze=freeze_img_encoder,
            )
        self.rnn = nn.LSTM(
            embedding_dim, hidden_dim, n_layers,
            dropout=dropout if n_layers > 1 else 0, batch_first=True,
        )
        self.dropout = nn.Dropout(dropout)

    def forward(self, src, img=None, lengths=None):
        embedded = self.dropout(self.embedding(src))
        if (img is None) != (self.img_encoder is None):
            raise ValueError("Image input must match the configured selector architecture")
        if img is not None:
            img_token = self.img_encoder(img).unsqueeze(1)
            embedded = torch.cat((img_token, embedded), dim=1)
            if lengths is not None:
                lengths = [length + 1 for length in lengths]
        if lengths is not None:
            embedded = pack_padded_sequence(embedded, lengths, batch_first=True, enforce_sorted=False)
        outputs, (hidden, cell) = self.rnn(embedded)
        if lengths is not None:
            outputs, _ = pad_packed_sequence(outputs, batch_first=True)
        return outputs, hidden, cell


class SeqClassifier(nn.Module):
    def __init__(self, input_dim, embedding_dim, hidden_dim, n_layers, dropout, num_cls,
                 img_shape=None, pretrain_img_encoder=False, freeze_img_encoder=True):
        super().__init__()
        self.encoder = Seq2SeqEncoder(
            input_dim, embedding_dim, hidden_dim, n_layers, dropout, img_shape,
            pretrain_img_encoder, freeze_img_encoder,
        )
        self.classifier = nn.Linear(hidden_dim, num_cls)

    def forward(self, src, img=None, lengths=None):
        _, hidden, _ = self.encoder(src, img, lengths)
        return self.classifier(hidden[-1])


def build_classifier(cfg, img_shape, *, load_checkpoint=False):
    # A complete checkpoint already contains the ResNet weights.
    return SeqClassifier(
        input_dim=cfg.action_dim,
        embedding_dim=128,
        hidden_dim=cfg.h_dim,
        n_layers=cfg.n_blocks,
        dropout=cfg.drop_p,
        num_cls=cfg.num_cls,
        img_shape=img_shape if cfg.use_img else None,
        pretrain_img_encoder=cfg.pretrain_img_encoder and not load_checkpoint,
        freeze_img_encoder=cfg.freeze_img_encoder,
    )
