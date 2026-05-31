import torch
import torch.nn as nn

from ..core import register
from .hybrid_encoder import HybridEncoder, TransformerEncoderLayer, CSPLayer, VGGBlock, RepNCSPELAN4
from ..extre_module.custom_nn.DSUB import DSUB
from ..extre_module.custom_nn.rgcspelan import RGCSPELAN
from ..extre_module.custom_nn.TSA import Token_Selective_Attention

__all__ = ['HybridEncoder_ELAN']


@register()
class HybridEncoder_ELAN(HybridEncoder):
    def __init__(self,
                 in_channels=[512, 1024, 2048],        # 输入特征图的通道数列表，例如来自骨干网络的不同层
                 feat_strides=[8, 16, 32],             # 输入特征图的步幅列表，表示特征图相对于输入图像的缩放比例
                 hidden_dim=256,                       # 隐藏层维度，所有特征图将被投影到这个维度
                 nhead=8,                              # Transformer 编码器中多头自注意力的头数
                 dim_feedforward=1024,                 # Transformer 编码器中前馈网络的维度
                 dropout=0.0,                          # Transformer 编码器中的 dropout 概率
                 enc_act='gelu',                       # Transformer 编码器中的激活函数类型
                 use_encoder_idx=[2],                  # 指定哪些层使用 Transformer 编码器（索引列表）
                 num_encoder_layers=1,                 # Transformer 编码器的层数
                 pe_temperature=10000,                 # 位置编码的温度参数，用于控制频率
                 expansion=1.0,                        # FPN 和 PAN 中特征扩展因子
                 depth_mult=1.0,                       # 深度乘数，用于调整网络深度
                 act='silu',                           # FPN 和 PAN 中使用的激活函数类型
                 eval_spatial_size=None,               # 评估时的空间尺寸 (H, W)，用于预计算位置编码
                 version='dfine',                      # 模型版本，决定使用哪些具体模块（如 'dfine' 或其他）
                 ):
        # 调用父类的构造函数
        super().__init__(in_channels, feat_strides, hidden_dim, nhead, dim_feedforward, dropout, enc_act,
                         use_encoder_idx, num_encoder_layers, pe_temperature, expansion, depth_mult, act,
                         eval_spatial_size, version)

        self.encoder = nn.ModuleList([
            Token_Selective_Attention(hidden_dim, nhead) for _ in range(len(use_encoder_idx))
        ])

        self.fpn_upsample_blocks = nn.ModuleList()
        self.fpn_blocks = nn.ModuleList()
        for _ in range(len(in_channels) - 1, 0, -1):  # 从高层到低层遍历
            self.fpn_upsample_blocks.append(DSUB(inc=hidden_dim))
            self.fpn_blocks.append(
                RGCSPELAN(2 * hidden_dim, hidden_dim)
                )

        # # PAN（路径聚合网络）：自底向上融合低层特征到高层特征
        self.pan_blocks = nn.ModuleList()  # PAN 融合块
        for _ in range(len(in_channels) - 1):  # 从低层到高层遍历
            # PAN 块，融合下采样后的低层特征和高层特征  out c=256(c2)
            self.pan_blocks.append(
                RGCSPELAN(2 * hidden_dim, hidden_dim)
                )

    def forward(self, feats):
        # 检查输入特征图数量是否与预期一致
        assert len(feats) == len(self.in_channels)  # feats是一个特征图列表

        # 输入投影：将所有特征图投影到 hidden_dim 通道，得到一个新的特征图列表
        proj_feats = [self.input_proj[i](feat) for i, feat in enumerate(feats)]

        # Transformer 编码器：对指定层进行特征增强
        if self.num_encoder_layers > 0:
            for i, enc_ind in enumerate(self.use_encoder_idx):
                h, w = proj_feats[enc_ind].shape[2:]  # 获取当前特征图的高度和宽度
                # 特征图维度：[B, C, H, W]
                memory = self.encoder[i](proj_feats[enc_ind])
                proj_feats[enc_ind] = memory

        # if self.num_encoder_layers > 0:
        #     for i, enc_ind in enumerate(self.use_encoder_idx):
        #         h, w = proj_feats[enc_ind].shape[2:]  # 获取当前特征图的高度和宽度
        #         # 将特征图展平并调整维度：[B, C, H, W] -> [B, H*W, C]
        #         src_flatten = proj_feats[enc_ind].flatten(2).permute(0, 2, 1)
        #         # 根据训练或评估模式选择位置编码
        #         if self.training or self.eval_spatial_size is None:
        #             # 训练时动态生成位置编码
        #             pos_embed = self.build_2d_sincos_position_embedding(
        #                 w, h, self.hidden_dim, self.pe_temperature).to(src_flatten.device)
        #         else:
        #             # 评估时使用预计算的位置编码
        #             pos_embed = getattr(self, f'pos_embed{enc_ind}', None).to(src_flatten.device)
        #
        #             # Transformer 编码器处理
        #         memory = self.encoder[i](src_flatten, pos_embed=pos_embed)
        #         # 将输出重塑回特征图形状：[B, H*W, C] -> [B, C, H, W]
        #         proj_feats[enc_ind] = memory.permute(0, 2, 1).reshape(-1, self.hidden_dim, h, w).contiguous()

        # FPN 融合：自顶向下融合高层特征到低层特征
        inner_outs = [proj_feats[-1]]  # 从最顶层特征图开始
        for idx in range(len(self.in_channels) - 1, 0, -1):
            feat_heigh = inner_outs[0]  # 当前高层特征
            feat_low = proj_feats[idx - 1]  # 当前低层特征
            # 横向卷积处理高层特征
            feat_heigh = self.lateral_convs[len(self.in_channels) - 1 - idx](feat_heigh)
            inner_outs[0] = feat_heigh
            # 上采样高层特征, default nearest(zuijinlin)
            upsample_feat = self.fpn_upsample_blocks[len(self.in_channels) - 1 - idx](feat_heigh)
            # 拼接上采样后的高层特征和低层特征，并通过 FPN 块处理
            inner_out = self.fpn_blocks[len(self.in_channels) - 1 - idx](
                torch.concat([upsample_feat, feat_low], dim=1))
            inner_outs.insert(0, inner_out)  # 将融合结果插入列表开头


        # PAN 融合：自底向上融合低层特征到高层特征，在FPN得到的结果列表上进行处理。
        outs = [inner_outs[0]]  # 从最底层特征图开始
        for idx in range(len(self.in_channels) - 1):
            feat_low = outs[-1]  # 当前低层特征
            feat_height = inner_outs[idx + 1]  # 当前高层特征
            # 下采样低层特征
            downsample_feat = self.downsample_convs[idx](feat_low)
            # 拼接下采样后的低层特征和高层特征，并通过 PAN 块处理
            out = self.pan_blocks[idx](torch.concat([downsample_feat, feat_height], dim=1))
            outs.append(out)  # 将融合结果添加到列表

        # 返回融合后的多尺度特征图(列表)
        return outs




