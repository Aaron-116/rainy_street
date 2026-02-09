"""
图像掩码过滤脚本
功能：去除原始图像在掩码中的部分，支持单个或多个掩码
"""

import os
from pathlib import Path
from PIL import Image
import numpy as np


def load_image(path):
    """加载图像并转换为numpy数组"""
    img = Image.open(path)
    return np.array(img)


def save_image(arr, path):
    """保存numpy数组为图像"""
    img = Image.fromarray(arr)
    img.save(path)


def get_file_with_ext(base_name, search_dir, extensions=['.png', '.jpg', '.jpeg', '.bmp', '.gif']):
    """
    尝试用不同扩展名查找文件

    Args:
        base_name: 文件基础名称（不含扩展名）
        search_dir: 搜索目录
        extensions: 尝试的扩展名列表

    Returns:
        找到的文件完整路径，或 None
    """
    for ext in extensions:
        file_path = os.path.join(search_dir, base_name + ext)
        if os.path.exists(file_path):
            return file_path
    return None


def apply_mask_filter(ori_path, a_mask_path, res_path, b_mask_path=None, 
                      ori_ext='.jpg', mask_ext='.png'):
    """
    应用掩码过滤，去除原始图像在掩码中的部分

    Args:
        ori_path: 原始图像目录
        a_mask_path: A掩码目录（必填）
        res_path: 结果保存目录
        b_mask_path: B掩码目录（可选）
        ori_ext: 原图扩展名（默认 '.jpg'）
        mask_ext: 掩码扩展名（默认 '.png'）
    """
    # 创建结果目录
    Path(res_path).mkdir(parents=True, exist_ok=True)

    # 获取所有原始图像文件
    ori_files = sorted([f for f in os.listdir(ori_path) 
                        if f.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp', '.gif'))])

    print(f"找到 {len(ori_files)} 张原始图像")

    # 收集所有掩码目录和扩展名
    mask_configs = [(a_mask_path, mask_ext)]
    if b_mask_path is not None:
        mask_configs.append((b_mask_path, mask_ext))

    print(f"使用 {len(mask_configs)} 个掩码目录")

    for img_name in ori_files:
        # 提取基础名称（不含扩展名）
        base_name = os.path.splitext(img_name)[0]
        
        # 结果文件名保持原图扩展名
        res_file = os.path.join(res_path, base_name + ori_ext)

        # 加载所有掩码
        masks = []
        for mask_path, mask_ext in mask_configs:
            mask_file = get_file_with_ext(base_name, mask_path, [mask_ext])
            if mask_file is None:
                print(f"警告: 掩码文件不存在: {base_name}{mask_ext}")
                break
            mask = load_image(mask_file)
            # 确保掩码是二值的
            mask_binary = (mask > 127).astype(np.uint8) * 255
            masks.append(mask_binary)
        else:
            # 所有掩码都成功加载
            # 合并掩码（任一掩码中存在的区域都需要去除）
            combined_mask = masks[0]
            for mask in masks[1:]:
                combined_mask = np.bitwise_or(combined_mask, mask)

            # 创建反向掩码（保留区域）
            inverse_mask = 255 - combined_mask

            # 加载原始图像
            ori_file = get_file_with_ext(base_name, ori_path, [ori_ext])
            if ori_file is None:
                print(f"警告: 原图文件不存在: {base_name}{ori_ext}")
                continue
            ori_img = load_image(ori_file)

            # 应用掩码
            if len(ori_img.shape) == 3:  # RGB图像
                filtered_img = np.zeros_like(ori_img)
                for i in range(3):
                    filtered_img[:, :, i] = ori_img[:, :, i] * (inverse_mask / 255.0)
            else:  # 灰度图像
                filtered_img = ori_img * (inverse_mask / 255.0)

            # 转换回uint8
            filtered_img = filtered_img.astype(np.uint8)

            # 保存结果
            save_image(filtered_img, res_file)
            print(f"处理完成: {base_name}{ori_ext}")

    print(f"所有图像已保存到: {res_path}")


if __name__ == "__main__":
    # 示例用法 - 原图为jpg，掩码为png
    ori_path = "/home/ps/zlg/3DGS/rainy_street/dataset/waymo_16/images/"      # 原始图像目录
    a_mask_path = "/home/ps/zlg/3DGS/drivestudio/data/waymo/processed/training/016/dynamic_masks/all/"            # A掩码目录（必填）
    res_path = "/home/ps/zlg/3DGS/rainy_street/dataset/waymo_16/images/"               # 结果保存目录
    # b_mask_path = "path/to/mask_b"          # B掩码目录（可选，注释掉则不使用）

    # 执行掩码过滤
    apply_mask_filter(ori_path, a_mask_path, res_path, b_mask_path=None, 
                      ori_ext='.jpg', mask_ext='.png')
