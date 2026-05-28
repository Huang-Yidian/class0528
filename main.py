import os
import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from torchvision import transforms, datasets
from torch.utils.data import DataLoader, ConcatDataset
from tqdm.notebook import tqdm
import matplotlib.pyplot as plt
import numpy as np

# [新增] 导入 clear_output 解决 NameError
from IPython.display import clear_output 

# [新增] 开启 cuDNN benchmark 提升固定输入尺寸的卷积速度
torch.backends.cudnn.benchmark = True 
Group = True
def get_norm(num_channels):
    if Group:
        return nn.GroupNorm(min(32, num_channels//4), num_channels)
    else:
        return nn.BatchNorm2d(num_channels)
    
class BasicBlock(nn.Module):
    expansion = 1   # 残差结构中主分支所采用的卷积核的个数是否发生变化。对于浅层网络，每个残差结构的第一层和第二层卷积核个数一样，故是1
    # 定义初始函数
    # in_channel输入特征矩阵深度，out_channel输出特征矩阵深度（即主分支卷积核个数）
    def __init__(self, in_channel, out_channel, stride=1, downsample=None):   # downsample对应虚线残差结构捷径中的1×1卷积
        super(BasicBlock, self).__init__()
        self.conv1 = nn.Conv2d(in_channels=in_channel, out_channels=out_channel,
                               kernel_size=3, stride=stride, padding=1,bias=False)  # 使用bn层时不使用bias
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv2d(in_channels=out_channel, out_channels=out_channel,
                               kernel_size=3, stride=1, padding=1,bias=False)  # 实/虚线残差结构主分支中第二层stride都为1
        self.downsample = downsample   # 默认是None
        self.bn1 = get_norm(out_channel) #nn.GroupNorm(out_channel//8,out_channel)
        self.bn2 = get_norm(out_channel) # nn.GroupNorm(out_channel//8,out_channel)

# 定义正向传播过程
    def forward(self, x):
        identity = x   # 捷径分支的输出值
        if self.downsample is not None:   # 对应虚线残差结构
            identity = self.downsample(x)
        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)
        out = self.conv2(out)
        out = self.bn2(out)   # 这里不经过relu激活函数
        out = out + identity
        out = self.relu(out)
        return out

class Bottleneck(nn.Module):
    """
    __init__
        in_channel：残差块输入通道数
        out_channel：残差块输出通道数
        stride：卷积步长
        downsample：在_make_layer函数中赋值，用于控制shortcut图片下采样 H/2 W/2
    """
    expansion = 4   # 残差块第3个卷积层的通道膨胀倍率
    def __init__(self, in_channel, out_channel, stride=1, downsample=None):
        super(Bottleneck, self).__init__()
        self.conv1 = nn.Conv2d(in_channels=in_channel, out_channels=out_channel, kernel_size=1, stride=1,bias=False)  
        self.conv2 = nn.Conv2d(in_channels=out_channel, out_channels=out_channel, kernel_size=3, stride=stride, padding=1,bias=False) 
        self.conv3 = nn.Conv2d(in_channels=out_channel, out_channels=out_channel*self.expansion, kernel_size=1, stride=1,bias=False) 
        self.relu = nn.ReLU(inplace=True)
        self.downsample = downsample
        self.bn1 = get_norm(out_channel) #nn.GroupNorm(out_channel//8,out_channel)
        self.bn2 = get_norm(out_channel) #nn.GroupNorm(out_channel//8,out_channel)
        self.bn3 = get_norm(out_channel) #nn.GroupNorm(out_channel//8,out_channel)

    def forward(self, x):
        identity = x    # 将原始输入暂存为shortcut的输出
        if self.downsample is not None:
            identity = self.downsample(x)   # 如果需要下采样，那么shortcut后:H/2，W/2。C: out_channel -> 4*out_channel(见ResNet中的downsample实现)
        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)
        out = self.conv2(out)
        out = self.bn2(out)
        out = self.relu(out)
        out = self.conv3(out)
        out = self.bn3(out)
        out = out + identity    
        out = self.relu(out)
        return out 

class ResNet(nn.Module): 
    def __init__(self,
                 inch,
                 block,   # 残差结构，Basicblock or Bottleneck
                 ch,
                 blocks_num,
                 strides):   # 为了能在ResNet网络基础上搭建更加复杂的网络，默认为True
        super(ResNet, self).__init__()

        self.in_channel = ch[0]   # 通过max pooling之后所得到的特征矩阵的深度
        self.conv1 = nn.Conv2d(inch, self.in_channel, kernel_size=7, stride=2,
                               padding=3,bias=False)   # 输入特征矩阵的深度为3（RGB图像），高和宽缩减为原来的一半
        self.bn1 = get_norm(self.in_channel) #nn.GroupNorm(self.in_channel//8,self.in_channel)
        self.relu = nn.ReLU(inplace=True) #
        self.maxpool = nn.MaxPool2d(kernel_size=3, stride=2, padding=1)   # 高和宽缩减为原来的一半
        self.layer1 = self._make_layer(block, ch[0],  blocks_num[0], stride=strides[0])   # 对应conv2_x
        self.layer2 = self._make_layer(block, ch[1], blocks_num[1], stride=strides[1])   # 对应conv3_x
        self.layer3 = self._make_layer(block, ch[2], blocks_num[2], stride=strides[2])   # 对应conv4_x
        self.layer4 = self._make_layer(block, ch[3], blocks_num[3], stride=strides[3])   # 对应conv5_x

        self.apply(self._init_weights)
        
    def _init_weights(self, m):
        if isinstance(m, nn.Conv2d):
            nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
            if m.bias is not None:
                nn.init.constant_(m.bias, 0)
        elif isinstance(m, (nn.BatchNorm2d, nn.GroupNorm)):
            nn.init.constant_(m.weight, 1)
            nn.init.constant_(m.bias, 0)
        
    def _make_layer(self, block, channel, block_num, stride=1):   # stride默认为1
        # block即BasicBlock/Bottleneck
        # channel即残差结构中第一层卷积层所使用的卷积核的个数
        # block_num即该层一共包含了多少层残差结构
        downsample = None

        # 左：输出的高和宽相较于输入会缩小；右：输入channel数与输出channel数不相等
        # 两者都会使x和identity无法相加
        if stride != 1 or self.in_channel != channel * block.expansion:  # ResNet-18/34会直接跳过该if语句（对于layer1来说）
            # 对于ResNet-50/101/152：
            # conv2_x第一层也是虚线残差结构，但只调整特征矩阵深度，高宽不需调整
            # conv3/4/5_x第一层需要调整特征矩阵深度，且把高和宽缩减为原来的一半
            norm_layer = get_norm(channel * block.expansion) # nn.GroupNorm((channel * block.expansion)//8,channel * block.expansion)
            downsample = nn.Sequential(       # 下采样
                nn.Conv2d(self.in_channel, channel * block.expansion, kernel_size=1, stride=stride,bias=False),
                norm_layer 
                )
        layers = []
        layers.append(block(self.in_channel,  # 输入特征矩阵深度，64
                            channel,  # 残差结构所对应主分支上的第一个卷积层的卷积核个数
                            downsample=downsample,
                            stride=stride))
        self.in_channel = channel * block.expansion

        for _ in range(1, block_num):   # 从第二层开始都是实线残差结构
            layers.append(block(self.in_channel,  # 对于浅层一直是64，对于深层已经是64*4=256了
                                channel))  # 残差结构主分支上的第一层卷积的卷积核个数
        # 通过非关键字参数的形式传入nn.Sequential
        return nn.Sequential(*layers)   # *加list或tuple，可以将其转换成非关键字参数，将刚刚所定义的一切层结构组合在一起并返回

    def forward(self, img, use_C1=False):
        x = (img - 0.45) / 0.25
        x = self.conv1(x)   # 7×7卷积层
        x = self.bn1(x)
        x = C1 = self.relu(x)
        x = self.maxpool(x)    # 3×3 max pool
        x = C2 = self.layer1(x) 
        x = C3 = self.layer2(x) 
        x = C4 = self.layer3(x) 
        x = C5 = self.layer4(x) 
        if not use_C1:
            return [C2,C3,C4,C5]
        else:
            return [C1,C2,C3,C4,C5]
    
def ResNet18(inch ):
    return ResNet(inch, BasicBlock, [64,128,256,512],[2,2,2,2], [1,2,2,2] )

def ResNet34(inch ):
    return ResNet(inch, BasicBlock, [64,128,256,512],[3,4,6,3], [1,2,2,2] )

def ResNet50(inch ):
    return ResNet(inch, Bottleneck, [64,128,256,512],[3,4,6,3], [1,2,2,2] )

def ResNet101(inch ):
    return ResNet(inch, Bottleneck, [64,128,256,512],[3,4,23,3], [1,2,2,2] )


# ==========================================
# 数据增强与可视化工具
# ==========================================
transform = transforms.Compose([
    transforms.Resize(256),
    transforms.RandomResizedCrop(224),
    transforms.ColorJitter(0.1, 0.1, 0.1, 0.05/3.14),
    transforms.RandomHorizontalFlip(),
    transforms.RandomVerticalFlip(),
    transforms.ToTensor(),
])

# [新增] 定义 transform_val，修复 visualize_feature_maps 中的未定义错误
transform_val = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
])

class CIFAR10WithOffset(datasets.CIFAR10):
    def __getitem__(self, index):
        img, label = super().__getitem__(index)
        return img, label + 100 

def get_dataloaders(batch_size=128):
    print("Loading datasets...")
    train_cifar100 = datasets.CIFAR100(root='./datasets/cifar100', train=True, transform=transform, download=True)
    train_cifar10 = CIFAR10WithOffset(root='./datasets/cifar10', train=True, transform=transform, download=True)
    
    train_dataset = ConcatDataset([train_cifar100, train_cifar10])
    
    train_loader = DataLoader(
        train_dataset, 
        batch_size=batch_size, 
        shuffle=True, 
        num_workers=16,
        pin_memory=True 
    )
    return train_loader

def visualize_feature_maps(model, device, epoch, num_layers_to_show=3):
    model.eval()
    demo_dataset = datasets.CIFAR10(root='./datasets/cifar10', train=False, transform=transform_val, download=True)
    img_tensor, _ = demo_dataset[0]
    img_tensor = img_tensor.unsqueeze(0).to(device)
    
    with torch.no_grad():
        features = model(img_tensor * 2 - 1)
        
    num_plots = min(num_layers_to_show, len(features))
    fig, axes = plt.subplots(1, num_plots + 1, figsize=(15, 3))
    
    orig_img = img_tensor.squeeze(0).cpu().numpy().transpose((1, 2, 0))
    axes[0].imshow(np.clip(orig_img, 0, 1))
    axes[0].set_title("Original Image")
    axes[0].axis('off')
    
    for i in range(num_plots):
        f_map = features[i].squeeze(0).cpu().numpy()
        f_map_single = f_map[0, :, :]
        f_map_single = (f_map_single - f_map_single.min()) / (f_map_single.max() - f_map_single.min() + 1e-5)
        
        axes[i+1].imshow(f_map_single, cmap='viridis')
        axes[i+1].set_title(f"Layer {i+1} Feature\n({features[i].shape[1]} channels)")
        axes[i+1].axis('off')
        
    plt.suptitle(f"Backbone Feature Maps Visualization (Epoch {epoch})")
    plt.show()

# ==========================================
# 训练主函数
# ==========================================
def run_demonstration():
    device = torch.device("cuda:2" if torch.cuda.is_available() else "cpu")
    print(f"🚀 Initializing training on device: {device}")

    train_loader = get_dataloaders(batch_size=128) 
    
    backbone = ResNet18(3) # 假设 ResNet18 已在之前的 Cell 定义
    
    weight_path = "./resnet18.pth"
    if os.path.exists(weight_path):
        ckpt = torch.load(weight_path, map_location="cpu", weights_only=False)
        backbone.load_state_dict(ckpt, strict=False)
        print("✅ Pre-trained backbone loaded.")
    else:
        print("⚠️ Warning: Pre-trained weights not found. Initializing from scratch.")

    predict = nn.Sequential(
        nn.Linear(512, 110), 
    )

    backbone = backbone.to(device)
    predict = predict.to(device)

    criterion = nn.CrossEntropyLoss().to(device)
    optimizer = optim.AdamW([
        {'params': backbone.parameters()},
        {'params': predict.parameters()}
    ], lr=1e-3, weight_decay=1e-4) 
    
    num_epochs = 10
    scheduler = optim.lr_scheduler.OneCycleLR(optimizer, max_lr=1e-2, total_steps=num_epochs * len(train_loader))

    # [新增] 初始化混合精度 Scaler
    scaler = torch.cuda.amp.GradScaler(enabled=torch.cuda.is_available())

    epoch_losses = []
    print("🔥 Starting training loop with dynamic visualization...")
    
    for epoch in range(num_epochs):
        backbone.train()
        predict.train()
        running_loss = 0.0
        
        loop = tqdm(train_loader, total=len(train_loader), desc=f"Epoch [{epoch+1}/{num_epochs}]", leave=True)
        
        for i, (images, labels) in enumerate(loop):
            # [修改] 使用 non_blocking=True 加速数据到 GPU 的传输
            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            
            optimizer.zero_grad()
            
            # [修改] 启用自动混合精度 (AMP) 提速
            with torch.cuda.amp.autocast(enabled=torch.cuda.is_available()):
                features_list = backbone(images * 2 - 1)
                final_features = features_list[-1] 
                
                outputs = F.adaptive_avg_pool2d(final_features, 1).view(final_features.size(0), -1)
                outputs = predict(outputs)
                loss = criterion(outputs, labels)

            # [修改] 使用 scaler 进行反向传播和优化
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            
            running_loss += loss.item()
            loop.set_postfix(loss=f"{loss.item():.4f}")
            
        clear_output(wait=True) 
        
        avg_loss_epoch = running_loss / len(train_loader)
        epoch_losses.append(avg_loss_epoch)
        
        plt.figure(figsize=(8, 4))
        plt.plot(range(1, len(epoch_losses) + 1), epoch_losses, label='Training Loss', marker='o')
        plt.xlabel('Epoch')
        plt.ylabel('Average Loss')
        plt.title(f'Pre-training Loss Curve (Current: {avg_loss_epoch:.4f})')
        plt.grid(True)
        plt.legend()
        plt.show() 
        
        visualize_feature_maps(backbone, device, epoch + 1)
        
        torch.save(backbone.state_dict(), "demo_pretrained.pth")
        print(f"✅ Epoch {epoch+1} finished, checkpoint saved.")
        
    print('🎉 Finished Demonstration Training with Visualizations!')

if __name__ == "__main__":
    run_demonstration()
