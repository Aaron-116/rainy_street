import torch
import numpy as np
from plyfile import PlyData, PlyElement
import os
import json


class Gaussian:
    def __init__(self, gaussian):
        self._xyz = gaussian['_means'].cpu().numpy()
        self._features_dc = gaussian['_features_dc'].cpu().numpy()
        self._features_rest = gaussian['_features_rest'].cpu().numpy()
        self._opacity = gaussian['_opacities'].cpu().numpy()
        self._scaling = gaussian['_scales'].cpu().numpy()
        self._rotation = gaussian['_quats'].cpu().numpy()

    def capture(self):
        return (
            3,
            self._xyz,
            self._features_dc,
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


if __name__ == '__main__':
    model_path = '/home/ps/zlg/3DGS/drivestudio/output/dynamic/v4/waymo/test_016_3cams_13/checkpoint_final.pth'
    model_key = 'RoadNodes'  # 默认使用RoadNodes作为模型键

    print(f"开始处理模型: {model_path}")

    # 自动保存为JSON
    dir_name = os.path.dirname(model_path)
    base_name = os.path.basename(model_path).replace('.pth', '')

    # 导出PLY

    export_ply(model_path, dir_name, model_key)

    print("处理完成!")