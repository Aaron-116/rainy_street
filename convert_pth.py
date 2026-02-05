import torch
import numpy as np
from plyfile import PlyData, PlyElement
import os
import json


class Gaussian:
    def __init__(self, gaussian):
        self._xyz = gaussian['_means'].cpu().numpy()
        features_dc = gaussian['_features_dc'].cpu().numpy()
        features_rest = gaussian['_features_rest'].cpu().numpy()
        
        # 确保 features_dc 的形状是 [N, 1, 3]
        # 如果已经是 3D，检查并调整；如果是 2D，需要 reshape
        if features_dc.ndim == 2:
            # 2D 形状 [N, 3] -> [N, 1, 3]
            features_dc = features_dc[:, np.newaxis, :]
        elif features_dc.ndim == 3:
            # 3D 形状，检查是否是 [N, 3, 1] 需要转置为 [N, 1, 3]
            if features_dc.shape[1] == 3 and features_dc.shape[2] == 1:
                features_dc = np.transpose(features_dc, (0, 2, 1))  # [N, 3, 1] -> [N, 1, 3]
            # 如果已经是 [N, 1, 3]，保持不变
        self._features_dc = features_dc
        
        # 确保 features_rest 的形状正确 [N, C, SH_coeffs]
        # 如果已经是 3D，保持不变；如果是 2D，需要根据情况处理
        if features_rest.ndim == 2:
            # 2D 形状，需要根据实际情况 reshape
            # 假设是 [N, C*SH_coeffs] 格式，需要知道 C 和 SH_coeffs
            # 这里先保持原样，让后续代码处理
            pass
        self._features_rest = features_rest
        
        self._opacity = gaussian['_opacities'].cpu().numpy()
        self._scaling = gaussian['_scales'].cpu().numpy()
        self._rotation = gaussian['_quats'].cpu().numpy()

    def capture(self):
        # __init__ 中已经确保 _features_dc 是 [N, 1, 3] 形状
        # 这里再次确认一下，以防万一
        features_dc = self._features_dc
        if features_dc.ndim == 2:
            # 如果是 2D [N, 3]，转换为 [N, 1, 3]
            features_dc = features_dc[:, np.newaxis, :]
        elif features_dc.ndim == 3 and features_dc.shape[1] == 3 and features_dc.shape[2] == 1:
            # 如果是 [N, 3, 1]，转置为 [N, 1, 3]
            features_dc = np.transpose(features_dc, (0, 2, 1))
        
        return (
            3,
            self._xyz,
            features_dc,  # 确保是 [N, 1, 3] 形状，与 gaussian_model.py 的 restore() 方法期望一致
            self._features_rest,
            self._scaling,
            self._rotation,
            self._opacity,
            # self.max_radii2D,
            # self.xyz_gradient_accum,
            # self.denom,
            # self.optimizer.state_dict(),
            # self.spatial_lr_scale,
        )

def save_ply(gaussian, out_path):
    xyz = gaussian._xyz
    normals = np.zeros_like(xyz)
    f_dc = gaussian._features_dc.reshape((gaussian._features_dc.shape[0], -1))
    f_rest = gaussian._features_rest.reshape((gaussian._features_rest.shape[0], -1))
    opacities = gaussian._opacity
    opa_mask = opacities < 0.3
    scale = gaussian._scaling
    rotation = gaussian._rotation
    rot_mask = rotation[:, 1:] > 0.1
    res = np.any(rot_mask, axis=1)

    def construct_list_of_attributes(gaussian):
        l = ['x', 'y', 'z', 'nx', 'ny', 'nz']
        # DC features
        for i in range(f_dc.shape[1]):
            l.append(f'f_dc_{i}')
        # Rest features
        for i in range(f_rest.shape[1]):
            l.append(f'f_rest_{i}')
        l.append('opacity')
        # Scales
        for i in range(scale.shape[1]):
            l.append(f'scale_{i}')
        # Quaternions
        for i in range(rotation.shape[1]):
            l.append(f'rot_{i}')
        return l

    dtype_full = [(attribute, 'f4') for attribute in construct_list_of_attributes(gaussian)]
    attribute_list = [xyz, normals, f_dc, f_rest, opacities, scale, rotation]

    elements = np.empty(xyz.shape[0], dtype=dtype_full)
    attributes = np.concatenate(attribute_list, axis=1)
    # do not save 'features_extra' for ply
    # attributes = np.concatenate((xyz, normals, f_dc, f_rest, opacities, scale, rotation, f_extra), axis=1)
    elements[:] = list(map(tuple, attributes))
    el = PlyElement.describe(elements, 'vertex')
    PlyData([el]).write(out_path)


def save_rigid_ply(gaussian, out_path, idx):
    xyz = gaussian._means
    normals = np.zeros_like(xyz)
    f_dc = gaussian._features_dc.reshape((gaussian._features_dc.shape[0], -1))
    f_rest = gaussian._features_rest.reshape((gaussian._features_rest.shape[0], -1))
    opacities = gaussian._opacity
    opa_mask = opacities < 0.3
    scale = gaussian._scaling
    rotation = gaussian._rotation
    rot_mask = rotation[:, 1:] > 0.1
    res = np.any(rot_mask, axis=1)

    def construct_list_of_attributes(gaussian):
        l = ['x', 'y', 'z', 'nx', 'ny', 'nz']
        # DC features
        for i in range(f_dc.shape[1]):
            l.append(f'f_dc_{i}')
        # Rest features
        for i in range(f_rest.shape[1]):
            l.append(f'f_rest_{i}')
        l.append('opacity')
        # Scales
        for i in range(scale.shape[1]):
            l.append(f'scale_{i}')
        # Quaternions
        for i in range(rotation.shape[1]):
            l.append(f'rot_{i}')
        return l

    dtype_full = [(attribute, 'f4') for attribute in construct_list_of_attributes(gaussian)]
    attribute_list = [xyz, normals, f_dc, f_rest, opacities, scale, rotation]

    elements = np.empty(xyz.shape[0], dtype=dtype_full)
    attributes = np.concatenate(attribute_list, axis=1)
    # do not save 'features_extra' for ply
    # attributes = np.concatenate((xyz, normals, f_dc, f_rest, opacities, scale, rotation, f_extra), axis=1)
    elements[:] = list(map(tuple, attributes))
    el = PlyElement.describe(elements, 'vertex')
    PlyData([el]).write(out_path)


def export_ply(pth_path, out_path, model_key='RoadNodes'):
    data = torch.load(pth_path)

    gaussian = data['models'][model_key]
    if model_key == 'RigidNodes':
        for i in range(gaussian['instances_ids'].shape[0]):
            mask = gaussian['points_ids'] == i
            mask = mask.squeeze(1)
            if not mask.any():
                continue
            ith_gaussian = {}
            ith_gaussian['_xyz'] = gaussian['_means'][mask]
            ith_gaussian['_rotation'] = gaussian['_quats'][mask]
            ith_gaussian['_scaling'] = gaussian['_scales'][mask]
            ith_gaussian['_features_dc'] = gaussian['_features_dc'][mask]
            ith_gaussian['_features_rest'] = gaussian['_features_rest'][mask]
            ith_gaussian['_opacity'] = gaussian['_opacities'][mask]
            ply_path = os.path.join(out_path, f"{model_key}_{i}.ply")
            save_rigid_ply(Gaussian(ith_gaussian), ply_path, i)
            print(f"PLY文件已导出至: {ply_path}")
    else:
        gaussian = Gaussian(gaussian)
        torch.save((gaussian.capture(), 30000), out_path + "/chkpnt" + model_key + ".pth")
        print(f"pth文件已导出至: {out_path}")


def export_pth(pth_path, out_path, model_keys, merged_key='MergedNodes', step=30000):
    """
    将多个 Node 的高斯合并到一起，并保存为单个 pth 文件。

    参数:
        pth_path: 原始 checkpoint 路径（包含 data['models'] 的大模型）
        out_path: 输出目录
        model_keys: 需要合并的 Node 名称列表，例如 ['RoadNodes', 'RigidNodes']
        merged_key: 合并后在文件名中使用的标识
        step: 保存到 pth 中的迭代步数标记
    """
    data = torch.load(pth_path, map_location='cpu')
    models = data['models']

    # 收集要合并的各个高斯
    gaussians = [models[k] for k in model_keys]

    merged = {}
    merge_fields = ['_means', '_features_dc', '_features_rest', '_opacities', '_scales', '_quats']
    for field in merge_fields:
        merged[field] = torch.cat([g[field] for g in gaussians], dim=0)

    gaussian = Gaussian(merged)
    save_path = os.path.join(out_path, f"chkpnt{merged_key}.pth")
    torch.save((gaussian.capture(), step), save_path)
    print(f"合并的 {model_keys} 已保存到: {save_path}")


if __name__ == '__main__':
    model_path = '/home/ps/zlg/3DGS/drivestudio/output/dynamic/v4/waymo/test_016_3cams_13/checkpoint_final.pth'
    model_key = ['RoadNodes', 'Background']  # 默认使用RoadNodes作为模型键

    print(f"开始处理模型: {model_path}")

    # 自动保存为JSON
    dir_name = os.path.dirname(model_path)
    base_name = os.path.basename(model_path).replace('.pth', '')

    # 导出PLY

    # export_ply(model_path, dir_name, model_key)
    export_pth(model_path, dir_name, model_key, 'static_nodes')
    print("处理完成!")