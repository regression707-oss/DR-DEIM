import torch.nn as nn
from ..core import register

from .hgnetv2 import HGNetv2, HG_Stage
from ..extre_module.ultralytics_nn.block import C2f_Block, C3k2_Block, C3_Block
from ..extre_module.custom_nn.StripBlock import StripBlock
from functools import partial
# Constants for initialization
kaiming_normal_ = nn.init.kaiming_normal_ 
zeros_ = nn.init.zeros_
ones_ = nn.init.ones_

__all__ = ['HGNetv2_Strip']

class HG_Stage_Strip(HG_Stage):
    def __init__(self, in_chs, mid_chs, out_chs, block_num, layer_num, downsample=True, light_block=False, kernel_size=3, use_lab=False, agg='se', drop_path=0., k2=None):
        super().__init__(in_chs, mid_chs, out_chs, block_num, layer_num, downsample, light_block, kernel_size, use_lab, agg, drop_path)

        # 2. 构建多个 HG_Block   
        blocks_list = []
        for i in range(block_num):
            blocks_list.append(  
                C3_Block(in_chs if i == 0 else out_chs, out_chs, module=partial(StripBlock, k2=k2), selfatt=False)
                #StripBlock(in_chs if i == 0 else out_chs, out_chs, k2=k2)
            )
     
        # 3. 将所有 HG_Block 组成一个顺序执行的模块
        self.blocks = nn.Sequential(*blocks_list)

@register()
class HGNetv2_Strip(HGNetv2):
    def __init__(self, name, use_lab=False, return_idx=..., freeze_stem_only=True, freeze_at=0, freeze_norm=True, pretrained=True, agg='se', local_model_dir='weight/hgnetv2/'):
        super().__init__(name, use_lab, return_idx, freeze_stem_only, freeze_at, freeze_norm, pretrained, agg, local_model_dir)

        stage_config = {
            # in_channels, mid_channels, out_channels, num_blocks, downsample, light_block, kernel_size, layer_num
            "stage1": [16, 16, 64, 1, False, False, 3, 3, 15, 'SB'],
            "stage2": [64, 32, 256, 1, True, False, 3, 3, 13, 'SB'],
            "stage3": [256, 64, 512, 2, True, True, 5, 3, 11, 'SB'],
            "stage4": [512, 128, 1024, 1, True, True, 5, 3, 9, 'SB'],
            # pre:5, 7, 9, 11-->7, 9, 11, 13--->9, 11, 13, 15(best)-->11, 13, 15, 17（15, 15, 15, 15)...
        }
        # stages
        self.stages = nn.ModuleList()
        for i, k in enumerate(stage_config):
            in_channels, mid_channels, out_channels, block_num, downsample, light_block, kernel_size, layer_num, k2, stage_type = \
            stage_config[k]
            if stage_type == 'HG':
                self.stages.append(
                    HG_Stage(
                        in_channels,
                        mid_channels,
                        out_channels,
                        block_num,
                        layer_num,
                        downsample,
                        light_block,
                        kernel_size,
                        use_lab,
                        agg))
            elif stage_type == 'SB':
                self.stages.append(
                    HG_Stage_Strip(
                        in_channels,
                        mid_channels,
                        out_channels,
                        block_num,
                        layer_num,
                        downsample,
                        light_block,
                        kernel_size,
                        use_lab,
                        agg,
                        k2=k2)
                )
