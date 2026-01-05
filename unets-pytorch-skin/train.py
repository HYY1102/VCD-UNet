import os
import numpy as np
import torch
import torch.optim as optim
from torch.utils.data import DataLoader
from nets.unet import Unet
from nets.unet_training import weights_init
from utils.callbacks import LossHistory
from utils.dataloader_medical import UnetDataset, unet_dataset_collate
from utils.utils_fit import fit_one_epoch_no_val
import os.path as osp
import torch.nn as nn  # 添加这一行导入nn模块

# 超参数调整区域
DATASET_PATH = "../new_data" # H:\Upppppdate\26\unet\unet_resnet\ori_data
EPOCHS = 150
BATCH_SIZE = 8
LEARNING_RATE = 1e-3
NUM_CLASSES = 2
MODEL_NAME = "VCD-UNet"
SAVE_PATH = osp.join("runs", MODEL_NAME)

# CCSAM注意力机制
class ChannelAttention(nn.Module):
    def __init__(self, in_planes, ratio=16):
        super(ChannelAttention, self).__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.max_pool = nn.AdaptiveMaxPool2d(1)

        self.fc1 = nn.Conv2d(in_planes, in_planes // ratio, 1, bias=False)
        self.relu1 = nn.ReLU()
        self.fc2 = nn.Conv2d(in_planes // ratio, in_planes, 1, bias=False)

        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        avg_out = self.fc2(self.relu1(self.fc1(self.avg_pool(x))))
        max_out = self.fc2(self.relu1(self.fc1(self.max_pool(x))))
        out = avg_out + max_out
        return self.sigmoid(out)

class SpatialAttention(nn.Module):
    def __init__(self, kernel_size=7):
        super(SpatialAttention, self).__init__()
        assert kernel_size in (3, 7), 'kernel size must be 3 or 7'
        padding = 3 if kernel_size == 7 else 1
        self.conv1 = nn.Conv2d(2, 1, kernel_size, padding=padding, bias=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        avg_out = torch.mean(x, dim=1, keepdim=True)
        max_out, _ = torch.max(x, dim=1, keepdim=True)
        x = torch.cat([avg_out, max_out], dim=1)
        x = self.conv1(x)
        return self.sigmoid(x)

class CCSAM(nn.Module):
    def __init__(self, in_planes, ratio=16, kernel_size=7):
        super(CCSAM, self).__init__()
        self.ca = ChannelAttention(in_planes, ratio)
        self.sa = SpatialAttention(kernel_size)

    def forward(self, x):
        out = x * self.ca(x)
        result = out * self.sa(out)
        return result


class Unet(nn.Module):
    def __init__(self, num_classes=2, pretrained=False, backbone="vgg16"):
        super(Unet, self).__init__()
        # 主干网络
        if backbone == "vgg16":
            from torchvision import models
            vgg = models.vgg16_bn(pretrained=pretrained)
            self.encoder = nn.ModuleList([
                vgg.features[:7],  # 输出通道：64
                vgg.features[7:14],  # 输出通道：128
                vgg.features[14:24],  # 输出通道：256
                vgg.features[24:34],  # 输出通道：512
                vgg.features[34:]  # 输出通道：512
            ])
        else:
            # 可以添加其他主干网络的实现
            pass

        # 解码部分
        self.up1 = nn.Sequential(
            nn.ConvTranspose2d(512, 256, 2, stride=2),
            nn.Conv2d(256, 256, 3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True)
        )
        self.up2 = nn.Sequential(
            nn.ConvTranspose2d(256, 128, 2, stride=2),
            nn.Conv2d(128, 128, 3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True)
        )
        self.up3 = nn.Sequential(
            nn.ConvTranspose2d(128, 64, 2, stride=2),
            nn.Conv2d(64, 64, 3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True)
        )
        self.up4 = nn.Sequential(
            nn.ConvTranspose2d(64, 64, 2, stride=2),
            nn.Conv2d(64, 64, 3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True)
        )

        # 跳跃连接部分添加CBAM注意力机制和通道调整
        self.cbam1 = CCSAM(512)
        self.cbam2 = CCSAM(256)
        self.cbam3 = CCSAM(128)
        self.cbam4 = CCSAM(64)

        # 添加通道调整层
        self.reduce1 = nn.Conv2d(512 + 256, 256, 1)  # 调整拼接后的通道数
        self.reduce2 = nn.Conv2d(256 + 128, 128, 1)
        self.reduce3 = nn.Conv2d(128 + 64, 64, 1)
        self.reduce4 = nn.Conv2d(64 + 64, 64, 1)

        # 最终分类层
        self.final = nn.Conv2d(64, num_classes, 1)

    def forward(self, x):
        # 编码部分
        e1 = self.encoder[0](x)
        e2 = self.encoder[1](e1)
        e3 = self.encoder[2](e2)
        e4 = self.encoder[3](e3)
        e5 = self.encoder[4](e4)

        # 解码部分
        d4 = self.up1(e5)
        d4 = torch.cat([self.cbam1(e4), d4], dim=1)
        d4 = self.reduce1(d4)  # 通道数调整为256

        d3 = self.up2(d4)
        d3 = torch.cat([self.cbam2(e3), d3], dim=1)
        d3 = self.reduce2(d3)  # 通道数调整为128

        d2 = self.up3(d3)
        d2 = torch.cat([self.cbam3(e2), d2], dim=1)
        d2 = self.reduce3(d2)  # 通道数调整为64

        d1 = self.up4(d2)
        d1 = torch.cat([self.cbam4(e1), d1], dim=1)
        d1 = self.reduce4(d1)  # 通道数调整为64

        # 最终输出
        out = self.final(d1)
        return out

def train_main(dataset_path=DATASET_PATH, epochs=EPOCHS, batch_size=BATCH_SIZE, lr=LEARNING_RATE,
               save_path=SAVE_PATH, num_classes=NUM_CLASSES):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')   # 本机使用的设备，如果没有GPU将会自动调整为CPU 无需调整
    input_shape = [512, 512]                                                # 图片输入大小
    dice_loss = True                                                       # 医学数据集设置为True可以一定精度，如果种类较多尽量不要使用
    focal_loss = True                                                      # 设置为True可解决正负样本不均衡的问题
    cls_weights = np.ones([num_classes], np.float32)                 # 初始化模型训练的损失函数权重
    num_workers = 0
    # 模型加载
    backbone = "vgg16"  # 主干特征提取网络，
    pretrained = True  # 是否采用预训练的模型,设置为true的时候将会自动下载主干特征网络在预训练网络上的模型。
    model = Unet(num_classes=num_classes, pretrained=pretrained, backbone=backbone)
    if not pretrained:
        weights_init(model)
    # weights_init(model)                                                  # 模型初始化，使用kaiming模型初始化
    model_train = model.train()                                            # 将模型设置为训练模式
    model_train = model_train.to(device)                                   # 将模型转移到你的设备上面
    loss_history = LossHistory(save_path, val_loss_flag=False)             # 模型保存路径
    # 获取训练数据集，数据集初始化
    train_lines = [x.split(".")[0] for x in os.listdir(osp.join(dataset_path, "Training_Images"))]
    train_dataset = UnetDataset(train_lines, input_shape, num_classes, True, dataset_path, "jpg", "jpg")
    gen = DataLoader(train_dataset, shuffle=True, batch_size=batch_size, num_workers=num_workers, pin_memory=True,
                     drop_last=True, collate_fn=unet_dataset_collate)
    epoch_step = len(train_lines) // batch_size
    # 获取测试数据集
    if epoch_step == 0:
        raise ValueError("无法加载数据集，请检查：\n1.是否是数据集过小。\n2.你的原图和标签数量和名称是否一致")
    optimizer = optim.Adam(model_train.parameters(), lr)                           # 设置模型的优化器
    lr_scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=1, gamma=0.96)   # 设置学习率的优化器

    for epoch in range(epochs):
        # 不需要经过验证的训练
        fit_one_epoch_no_val(model_train, model, loss_history, optimizer, epoch, epoch_step, gen, epochs, device,
                             dice_loss, focal_loss, cls_weights, num_classes, save_path=save_path, model_save_gap=10)
        # 训练的过程中同时验证， 加入测试数据集会引来配置的麻烦，暂时只训练
        # fit_one_epoch(model_train, model, loss_history, optimizer, epoch, epoch_step, epoch_step_val, gen, gen_val,
        #               Epoch,
        #               cuda, dice_loss, focal_loss, cls_weights, num_classes)
        lr_scheduler.step()

if __name__ == '__main__':
    # 启动训练过程，模型将会保存在runs目录下
    train_main()