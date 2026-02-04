import torch
import torch.nn as nn
from torchvision import transforms
from PIL import Image
import matplotlib.pyplot as plt
import numpy as np
import requests
from io import BytesIO
import os
from scaling_painting_style_transfer.vgg_gatys import VGG


# ----------------------------
# 1. 图像预处理（VGG 标准输入）
# ----------------------------
def preprocess_image(image_path=None, image_url=None):
    if image_url:
        response = requests.get(image_url)
        img = Image.open(BytesIO(response.content)).convert('RGB')
    else:
        img = Image.open(image_path).convert('RGB')

    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])
    tensor = transform(img).unsqueeze(0)  # [1, C, H, W]
    return tensor, img

# ----------------------------
# 3. 可视化特征图
# ----------------------------

def visualize_feature_maps(original_img, features, name):
    """
    可视化原始图像 + 前16个特征图（4x4网格）
    :param original_img: PIL.Image 对象（原始图像）
    :param features: torch.Tensor，形状为 [1, C, H, W]
    """
    features = features.cpu().numpy()[0]  # [C, H, W]
    num_features = min(64, features.shape[0])  # 最多取16个

    # 创建图形：1行，5列（1列原始图 + 4列特征图网格）
    # 创建图形：整体布局是9列（1列原始图 + 8列特征图网格），8行（每行8个特征图）
    fig = plt.figure(figsize=(30, 30))  # 特征图（4x4 网格，占据后面4列，每列4行 → 共16张）

    # 使用 GridSpec 更灵活地控制子图布局
    from matplotlib.gridspec import GridSpec
    gs = GridSpec(8, 9, figure=fig, wspace=0.1, hspace=0.1)  # 8 行 9 列

    # 原始图像跨8行放在第0列
    ax_img = fig.add_subplot(gs[:, 0])
    ax_img.imshow(original_img)
    ax_img.set_title("Original Image", fontsize=16)
    ax_img.axis('off')

    # 特征图放在第1～8列（共8列），每列8行
    for i in range(num_features):
        row = i % 8
        col = i // 8 + 1  # 加1是因为第一列是原始图像
        ax = fig.add_subplot(gs[row, col])
        fmap = features[i]
        # 归一化到 [0, 1]
        fmap = (fmap - fmap.min()) / (fmap.max() - fmap.min())
        ax.imshow(fmap, cmap='viridis')  # 'viridis' 或者 'gray'
        ax.set_title(f"Ch {i + 1}", fontsize=8)
        ax.axis('off')

    plt.suptitle(f"Feature Maps from Layer '{name}' ", fontsize=20)
    plt.savefig(f'vgg_features/featrues_{name}.png', dpi = 300)
    plt.show()

# ----------------------------
# 4. 主程序
# ----------------------------
if __name__ == "__main__":
    # === 配置 ===
    # 方式1：使用本地图片
    # image_path = "your_image.jpg"
    # 方式2：使用网络图片（示例：街景）
    image_url = "/home/ps/zlg/3DGS/SGSST/dataset/styles/rainy_street_3.jpg"

    # 指定要可视化的 VGG19 层（常见选项见下方注释）
    target_layer = ['r51']  # 对应 conv1_2
    # 其他常用层：
    # 'features.0'  -> conv1_1
    # 'features.2'  -> conv1_2
    # 'features.5'  -> conv2_1
    # 'features.7'  -> conv2_2
    # 'features.10' -> conv3_1
    # 'features.12' -> conv3_2
    # 'features.14' -> conv3_3
    # 'features.16' -> conv3_4
    # 'features.19' -> conv4_1
    # 'features.25' -> conv4_3
    # 'features.35' -> conv5_3

    # === 加载图像 ===
    input_tensor, original_img = preprocess_image(image_path=image_url)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    input_tensor = input_tensor.to(device)

    # === 加载 VGG19（不带分类头）===
    model_path = 'scaling_painting_style_transfer/model/vgg_conv.pth'
    vgg = VGG()  # 不自动下载
    vgg.load_state_dict(torch.load(model_path, map_location=device))
    vgg.eval()
    if torch.cuda.is_available():
        vgg.to("cuda")

    # === 提取特征 ===
    with torch.no_grad():
        out = vgg(input_tensor, target_layer)
        features = out[0]

    if features is not None:
        print(f"Extracted feature shape: {features.shape}")  # e.g., [1, 64, 112, 112]
    else:
        print("Failed to extract features.")

    # === 可视化 ===
    if features is not None:
        visualize_feature_maps(original_img, features, target_layer[0])