

import math
import torch
import torchvision
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange, repeat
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

    def __init__(self,input_shape,output_size,pretrained=False,freeze=False,remove_layer_num=2):
        super().__init__()
        assert remove_layer_num <= 5, "[error] please only remove <=5 layers"
        layers = list(torchvision.models.resnet18(pretrained=pretrained).children())[
            :-remove_layer_num
        ]
        self.remove_layer_num = remove_layer_num
        assert (
            len(input_shape) == 3
        ), "[error] input shape of resnet should be (C, H, W)"


        in_channels = input_shape[0]
        if in_channels != 3:  # has eye_in_hand, increase channel size
            conv0 = nn.Conv2d(
                in_channels=in_channels,
                out_channels=64,
                kernel_size=(7, 7),
                stride=(2, 2),
                padding=(3, 3),
                bias=False,
            )
            self.conv0 = conv0

            self.resnet18_base = nn.Sequential(*layers[1:4])
        
            self.block_1 = layers[4][0]
            self.block_2 = layers[4][1]
            self.block_3 = layers[5][0]
            self.block_4 = layers[5][1]
            self.blocks = [self.block_1,self.block_2,self.block_3,self.block_4]
            ### 2. project the encoded input to a latent space
            x = torch.zeros(1, *input_shape)
            y = self.block_4(
            self.block_3(self.block_2(self.block_1(self.resnet18_base(self.conv0(x)))))
        )
        else:
            self.conv0 = None
            self.resnet18_base = nn.Sequential(*layers[0:4])
            self.block_1 = layers[4][0]
            self.block_2 = layers[4][1]
            self.block_3 = layers[5][0]
            self.block_4 = layers[5][1]
            self.blocks = [self.block_1,self.block_2,self.block_3,self.block_4]
            ### 2. project the encoded input to a latent space
            x = torch.zeros(1, *input_shape)
            y = self.block_4(
            self.block_3(self.block_2(self.block_1(self.resnet18_base(x))))
        )

        output_shape = y.shape  # compute the out dim

        if freeze:
            for param in self.resnet18_base.parameters():
                param.requires_grad = False
           
            for block in self.blocks:
                for param in block.parameters():
                    param.requires_grad = False


        # self.projection_layer = SpatialProjection(output_shape[1:], output_size)
        self.projection_layer = SpatialProjection(output_shape[1:], output_size)
        self.output_shape = self.projection_layer(y).shape
        
    def forward(self, x,):
        # # preprocess
        # preprocess = nn.Sequential(self.normlayer)
        # x = preprocess(x)
        if self.conv0 is not None:
            x = self.conv0(x)
        try:
            h = self.resnet18_base(x)
        except TypeError as e:
            print("Caught a TypeError:", e)
            print("Input Type:", type(x))
            print("Input shape:", x.shape)
            # print("Weight Type:", type(conv_layer.weight))
            # print("Bias Type:", type(conv_layer.bias))
            # print("Stride:", conv_layer.stride)
            # print("Padding:", conv_layer.padding)
            # print("Dilation:", conv_layer.dilation)
        for block in self.blocks:
            h = block(h)

        h = self.projection_layer(h)
        return h
        
class Seq2SeqEncoder(nn.Module):
    def __init__(self, input_dim, embedding_dim, hidden_dim, n_layers, dropout,img_shape=None):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.n_layers = n_layers
        self.embedding = nn.Linear(input_dim, embedding_dim)
        # 加入img_encoder 
        if img_shape is not None:
            self.img_encoder = ResnetEncoder(img_shape,embedding_dim,freeze=True)

        self.rnn = nn.LSTM(
            embedding_dim, hidden_dim, n_layers, 
            dropout=dropout if n_layers > 1 else 0,batch_first=True,
        )  # 只有多层才加dropout
        self.dropout = nn.Dropout(dropout)

    def forward(self, src, img=None,lengths=None):
        embedded = self.dropout(self.embedding(src))  # [src_len, batch_size, embedding_dim]
        # import pdb;pdb.set_trace()
        
        if img is not None:
            img_token = self.img_encoder(img)
            img_token = img_token.unsqueeze(1)
            # import pdb;pdb.set_trace()
            embedded = torch.cat((img_token,embedded),dim=1)
        
        if lengths is not None:
            embedded = pack_padded_sequence(embedded, lengths, batch_first=True, enforce_sorted=False)
            outputs, (hidden, cell) = self.rnn(embedded)
            outputs, _ = pad_packed_sequence(outputs, batch_first=True)
        else:
            outputs, (hidden, cell) = self.rnn(embedded)
        return outputs, hidden, cell

class SeqClassifier(nn.Module):
    def __init__(self, input_dim, embedding_dim, hidden_dim, n_layers, dropout, num_cls,img_shape=None):
        super().__init__()
        self.encoder = Seq2SeqEncoder(input_dim, embedding_dim, hidden_dim, n_layers, dropout,img_shape)
        self.classifier = nn.Linear(hidden_dim, num_cls)

    def forward(self, src,img=None,lengths=None):
        outputs, hidden, cell = self.encoder(src,img,lengths)    # src: [src_len, batch]
        # hidden: [n_layers, batch, hidden_dim]
        feature = hidden[-1]  # [batch, hidden_dim]
        logits = self.classifier(feature)  # [batch, num_classes]
        return logits




if __name__=="__main__":
    print("test image encoder:")
    input_img = torch.randn(8,6,124,124)
    image_encoder = ResnetEncoder((3,124,124),256,freeze=True)
    input_dim = 7
    embedding_dim = 256
    hidden_dim = 512
    n_layers = 2
    dropout = 0.5
    classifier =SeqClassifier(input_dim, embedding_dim, hidden_dim, n_layers, dropout,10,img_shape=(6,124,124))
    src = torch.randn(8,200,7)  #  batch size 32
    outputs= classifier(src,input_img)
    print("classifer input shape:{},output shape:{}".format(src.shape,outputs.shape))
