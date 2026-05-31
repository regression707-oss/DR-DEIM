import os, sys
sys.path.append(os.path.dirname(os.path.abspath(__file__)) + '/../../../..')
  
import warnings 
warnings.filterwarnings('ignore')  
from calflops import calculate_flops
   
import torch 
import torch.nn as nn
from engine.extre_module.ultralytics_nn.conv import Conv, RepConv, autopad 
from engine.extre_module.torch_utils import model_fuse_test


class RGCSPELAN(nn.Module):
    def __init__(self, c1, c2, n=1, scale=0.5, e=0.5):
        super(RGCSPELAN, self).__init__()  
 
        # 计算中间通道数量
        self.c = int(c2 * e)  # 隐藏通道数
        self.mid = int(self.c * scale)  # 经过缩放后的中间通道数

        #self.cv0 = Conv(c1, c2, 1, 1, act=False)   # 残差调用

        # 1x1卷积用于将输入特征拆分为两个部分（后续用于chunk或split）
        self.cv1 = Conv(c1, 2 * self.c, 1, 1)  
        
        # 最终的1x1卷积层，用于整合所有处理后的特征
        self.cv2 = Conv(self.c + self.mid * (n + 1), c2, 1)
        
        # 3x3卷积，处理输入特征的第二部分  
        self.cv3 = RepConv(self.c, self.mid, 3)    
    
        # 一系列额外的3x3卷积层，用于进一步特征提取   
        self.m = nn.ModuleList(Conv(self.mid, self.mid, 3) for _ in range(n - 1))

        # 1x1卷积，用于进一步处理最后阶段的特征
        self.cv4 = Conv(self.mid, self.mid, 1)
  
    def forward(self, x):

        # 步骤1: 使用1x1卷积将输入特征拆分成两部分    
        y = list(self.cv1(x).chunk(2, 1))
        
        # 步骤2: 对拆分的第二部分应用3x3卷积
        y[-1] = self.cv3(y[-1])
        
        # 步骤3: 依次通过多个3x3卷积进行特征提取
        y.extend(m(y[-1]) for m in self.m) 
   
        # 步骤4: 使用1x1卷积进一步提取特征
        y.append(self.cv4(y[-1]))
        
        # 步骤5: 将所有处理后的特征图拼接，并通过最终1x1卷积得到输出
        return self.cv2(torch.cat(y, 1))
  
if __name__ == '__main__':    
    RED, GREEN, BLUE, YELLOW, ORANGE, RESET = "\033[91m", "\033[92m", "\033[94m", "\033[93m", "\033[38;5;208m", "\033[0m"
    device = torch.device('cuda') if torch.cuda.is_available() else torch.device('cpu')   
    batch_size, in_channel, out_channel, height, width = 1, 16, 32, 32, 32     
    inputs = torch.randn((batch_size, in_channel, height, width)).to(device)  
 
    module = RGCSPELAN(in_channel, out_channel, n=2, scale=0.5, e=0.5).to(device)  
     
    outputs = module(inputs)
    print(GREEN + f'inputs.size:{inputs.size()} outputs.size:{outputs.size()}' + RESET)  
   
    print(GREEN + 'test reparameterization.' + RESET) 
    module = model_fuse_test(module)
    outputs = module(inputs)   
    print(GREEN + 'test reparameterization done.' + RESET)    

    print(ORANGE)    
    flops, macs, _ = calculate_flops(model=module,    
                                     input_shape=(batch_size, in_channel, height, width), 
                                     output_as_string=True,     
                                     output_precision=4,     
                                     print_detailed=True) 
    print(RESET)   
