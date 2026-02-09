# Source code for 
# SGSST: Scaling Gaussian Splatting Style Transfer
# Bruno Galerne   Jianling WANG   Lara Raad   Jean-Michel Morel
# Preprint: https://arxiv.org/abs/2412.03371
# Project webpage: https://www.idpoisson.fr/galerne/sgsst/
# Github: https://github.com/JianlingWANG2021/SGSST/
import sys
sys.path.append('/home/ps/zlg/3DGS/rainy_street/gaussian-splatting-d9fad7b3450bf4bd29316315032d57157e23a515')
import os
from os import makedirs
import torch
from random import randint
from utils.loss_utils import l1_loss, ssim
from gaussian_renderer import render, network_gui
from scene import Scene, GaussianModel
from utils.general_utils import safe_state
import uuid
from tqdm import tqdm
from utils.image_utils import psnr
from argparse import ArgumentParser, Namespace
from arguments import ModelParams, PipelineParams, OptimizationParams
import  matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

import numpy
import torch.nn.functional as F
import torchvision
from torchvision import transforms


# import from spst:
from PIL import Image
Image.MAX_IMAGE_PIXELS = 1000000000
from PIL import ImageFile
ImageFile.LOAD_TRUNCATED_IMAGES = True
from scaling_painting_style_transfer.vgg_by_blocks import VGG_BY_BLOCKS  
from scaling_painting_style_transfer.vgg_gatys import VGG, prep, postp   # code from Gatys' repo https://github.com/leongatys/PytorchNeuralStyleTransfer
from scaling_painting_style_transfer.utils import resize_height_pil, zoomout_pil



try:
    from torch.utils.tensorboard import SummaryWriter
    TENSORBOARD_FOUND = True
except ImportError:
    TENSORBOARD_FOUND = False


def training(dataset, opt, pipe, testing_iterations, saving_iterations, checkpoint_iterations, checkpoint, debug_from, fn_style_img_road, fn_style_img_nonroad, args):

    #get VGG network (from https://github.com/leongatys/PytorchNeuralStyleTransfer)
    vgg = VGG()
    model_dir = os.path.join(os.getcwd(), 'scaling_painting_style_transfer/model')
    #Available here:https://drive.google.com/uc?id=1lLSi8BXd_9EtudRbIwxvmTQ3Ms-Qh6C8&export=download
    vgg.load_state_dict(torch.load(os.path.join(model_dir,'vgg_conv.pth')))


    for param in vgg.parameters():
        param.requires_grad = False
    if torch.cuda.is_available():
        vgg.to("cuda")

    style_layers = ['r11', 'r21']
    content_layers = ['r42']
    loss_layers = style_layers + content_layers

    weights_Gram_matrices = [0.1, 0.01]  # 极低 Gram 权重
    wmeanstd = 1.0  # 降低 mean/std 权重
    weights_layers_means = [w * wmeanstd for w in weights_Gram_matrices]
    weights_layers_stds = weights_layers_means
    style_weights = (weights_Gram_matrices, weights_layers_means, weights_layers_stds)
    content_weights = [args.content_weights]


    first_iter = 0
    tb_writer = prepare_output_and_logger(dataset)
    gaussians = GaussianModel(dataset.sh_degree )
    scene = Scene(dataset, gaussians)
    gaussians.training_setup(opt)
    if checkpoint:
        (model_params, first_iter) = torch.load(checkpoint)
        gaussians.restore(model_params, opt)

    bg_color = [1, 1, 1] if dataset.white_background else [0, 0, 0]
    background = torch.tensor(bg_color, dtype=torch.float32, device="cuda" )


    img_W = scene.getTrainCameras()[0].image_width
    img_H = scene.getTrainCameras()[0].image_height

    #determine how many scales used
    if args.resize_images[0]  <= 0 :
         wco, hco = img_W, img_H
         image_sizes = [min(wco,hco)]
         while image_sizes[0]> args.min_size_threshold:
              image_sizes.insert(0,image_sizes[0]//2)
         nbscales = len(image_sizes)
         args.resize_images = [x*1.0/image_sizes[-1]  for x in image_sizes]
         args.weight_images = [1.]* nbscales

    if args.optimize_size <=0 :
         args.optimize_size = args.resize_images[0]

    # -----------------------------
    # 为道路 / 非道路分别准备风格图像与 VGG 目标
    # -----------------------------

    def _load_and_resize_style(fn_style_img):
        style_img_pil_hr_local = Image.open(fn_style_img).convert("RGB")
        hco_local, wco_local = img_H, img_W
        if min(style_img_pil_hr_local.width, style_img_pil_hr_local.height) > 1.1 * min(hco_local, wco_local):
            ratio_local = float(min(hco_local, wco_local)) / float(min(style_img_pil_hr_local.width, style_img_pil_hr_local.height))
        else:
            ratio_local = 1.0
        new_height_local = round(float(style_img_pil_hr_local.height) * ratio_local)
        style_img_pil_hr_local = resize_height_pil(style_img_pil_hr_local, new_height_local)
        return style_img_pil_hr_local, new_height_local

    # 读取两张风格图
    style_img_pil_hr_road, new_height_road = _load_and_resize_style(fn_style_img_road)
    style_img_pil_hr_nonroad, new_height_nonroad = _load_and_resize_style(fn_style_img_nonroad)

    # 保存一下，用于可视化检查
    style_img_pil_hr_road.save(os.path.join(args.model_path, "style_image_road.png"))
    style_img_pil_hr_nonroad.save(os.path.join(args.model_path, "style_image_nonroad.png"))

    # style_targets_by_blocks_arr 是一个 dict：{"road": [...], "nonroad": [...]}
    style_targets_by_blocks_arr = {"road": [], "nonroad": []}

    # 多尺度风格目标（道路）
    for i in range(len(args.resize_images)):
          style_image = resize_height_pil(style_img_pil_hr_road, round(new_height_road * args.resize_images[i]))
          style_image.save(os.path.join(args.model_path, f"style_image_road_{int(1/args.resize_images[i])}.png"))
          style_image = prep(style_image).unsqueeze(0).to("cuda")
          vgg_blocks_style_img = VGG_BY_BLOCKS(vgg, style_image, style_layers, content_layers = [])
          style_targets = vgg_blocks_style_img.global_Gram_matrices_means_and_stds()
          # 调试：检查风格目标
          G_targets, mu_targets, s_targets = style_targets
          print(f"[INIT] road scale {args.resize_images[i]}: G min={G_targets[0].min():.4f}, max={G_targets[0].max():.4f}")
          print(f"[INIT] road scale {args.resize_images[i]}: mu min={mu_targets[0].min():.4f}, max={mu_targets[0].max():.4f}")
          print(f"[INIT] road scale {args.resize_images[i]}: s min={s_targets[0].min():.4f}, max={s_targets[0].max():.4f}")
          style_targets_by_blocks_arr["road"].append(style_targets)

    # 多尺度风格目标（非道路）
    for i in range(len(args.resize_images)):
          style_image = resize_height_pil(style_img_pil_hr_nonroad, round(new_height_nonroad * args.resize_images[i]))
          style_image.save(os.path.join(args.model_path, f"style_image_nonroad_{int(1/args.resize_images[i])}.png"))
          style_image = prep(style_image).unsqueeze(0).to("cuda")
          vgg_blocks_style_img = VGG_BY_BLOCKS(vgg, style_image, style_layers, content_layers = [])
          style_targets = vgg_blocks_style_img.global_Gram_matrices_means_and_stds()
          # 调试：检查风格目标
          G_targets, mu_targets, s_targets = style_targets
          print(f"[INIT] nonroad scale {args.resize_images[i]}: G min={G_targets[0].min():.4f}, max={G_targets[0].max():.4f}")
          print(f"[INIT] nonroad scale {args.resize_images[i]}: mu min={mu_targets[0].min():.4f}, max={mu_targets[0].max():.4f}")
          print(f"[INIT] nonroad scale {args.resize_images[i]}: s min={s_targets[0].min():.4f}, max={s_targets[0].max():.4f}")
          style_targets_by_blocks_arr["nonroad"].append(style_targets)

    # 预优化阶段（optimize_iteration）用的目标，同样为两个区域各一套
    style_targets_by_blocks_gradopt = {}
    if args.optimize_iteration > 0:
          style_image = resize_height_pil(style_img_pil_hr_road, round(new_height_road * args.optimize_size))
          style_image = prep(style_image).unsqueeze(0).to("cuda")
          vgg_blocks_style_img = VGG_BY_BLOCKS(vgg, style_image, style_layers, content_layers = [])
          style_targets_by_blocks_gradopt["road"] = vgg_blocks_style_img.global_Gram_matrices_means_and_stds()

          style_image = resize_height_pil(style_img_pil_hr_nonroad, round(new_height_nonroad * args.optimize_size))
          style_image = prep(style_image).unsqueeze(0).to("cuda")
          vgg_blocks_style_img = VGG_BY_BLOCKS(vgg, style_image, style_layers, content_layers = [])
          style_targets_by_blocks_gradopt["nonroad"] = vgg_blocks_style_img.global_Gram_matrices_means_and_stds()


    prep_tensor_img = transforms.Compose([
                           transforms.Lambda(lambda x: x[torch.LongTensor([2,1,0])]), #turn to BGR
                           transforms.Normalize(mean=[0.40760392, 0.45795686, 0.48501961], #subtract imagenet mean
                                                std=[1,1,1]),
                           transforms.Lambda(lambda x: x.mul_(255)),
                          ])


    l = [
            {'params': [gaussians._features_dc], 'lr': args.feature_lr, "name": "f_dc"},
        ]

    gaussians.optimizer = torch.optim.Adam(l, lr=0.0, eps=1e-15)

    iter_start = torch.cuda.Event(enable_timing = True)
    iter_end = torch.cuda.Event(enable_timing = True)

    viewpoint_stack = None
    ema_loss_for_log = 0.0
    progress_bar = tqdm(range(first_iter, opt.iterations), desc="Training progress")
    first_iter += 1
    for iteration in range(first_iter, opt.iterations + 1):
        if network_gui.conn == None:
            network_gui.try_connect()
        while network_gui.conn != None:
            try:
                net_image_bytes = None
                custom_cam, do_training, pipe.convert_SHs_python, pipe.compute_cov3D_python, keep_alive, scaling_modifer = network_gui.receive()
                if custom_cam != None:
                    net_image = render(custom_cam, gaussians, pipe, background, scaling_modifer)["render"]
                    net_image_bytes = memoryview((torch.clamp(net_image, min=0, max=1.0) * 255).byte().permute(1, 2, 0).contiguous().cpu().numpy())
                network_gui.send(net_image_bytes, dataset.source_path)
                if do_training and ((iteration < int(opt.iterations)) or not keep_alive):
                    break
            except Exception as e:
                network_gui.conn = None

        iter_start.record()

        gaussians.update_learning_rate(iteration)

        # Pick a random Camera
        if not viewpoint_stack:
            viewpoint_stack = scene.getTrainCameras().copy()
        viewpoint_cam = viewpoint_stack.pop(randint(0, len(viewpoint_stack)-1))

        # Render
        if (iteration - 1) == debug_from:
            pipe.debug = True
        render_pkg = render(viewpoint_cam, gaussians, pipe, background)
        image, viewspace_point_tensor, visibility_filter, radii = render_pkg["render"], render_pkg["viewspace_points"], render_pkg["visibility_filter"], render_pkg["radii"]

        image.retain_grad()

        # Loss
        gt_image = viewpoint_cam.original_image.cuda()
        Ll1 = l1_loss(image, gt_image)

        # -----------------------------
        # 掩码：道路 / 非道路
        # 假设用户已有基于 viewpoint_cam 的道路掩码加载逻辑，
        # 请在此处替换为自己的函数，要求返回 [1,1,H,W] 或 [1,H,W] 的 float tensor，取值 0~1。
        # 这里先给出一个占位函数调用：
        if hasattr(viewpoint_cam, "road_mask"):
            road_mask = viewpoint_cam.road_mask.to(image.device)
        else:
            raise RuntimeError("viewpoint_cam.road_mask 未定义，请在 Scene / Camera 中为每个视角提供道路掩码 tensor，形状为 [1,1,H,W] 或 [1,H,W]。")

        if road_mask.dim() == 3:
            road_mask = road_mask.unsqueeze(1)  # [1,1,H,W]
        nonroad_mask = 1.0 - road_mask

        if iteration % 100 == 0:
            gt_numpy_image = gt_image.detach().cpu().numpy().transpose(1,2,0)
            numpy_image = image.detach().cpu().numpy().transpose(1,2,0)
            fig, axes = plt.subplots(1, 2, figsize=(20, 10))  # 创建一个包含两列的 subplot
            axes[0].imshow(gt_numpy_image)
            axes[0].set_title('gt_image')
            axes[0].axis('off')  # 隐藏坐标轴
            axes[1].imshow(numpy_image)
            axes[1].set_title('image')
            axes[1].axis('off')
            plt.savefig(f'output/view/check_{iteration}.png')


        # optimize the style transfer loss at the lowest resolution for first part of iterations
        if args.optimize_iteration >0 and  iteration - first_iter < args.optimize_iteration :

                    # 预处理并缩放到 optimize_size
                    rgb_pred_full = prep_tensor_img(image).unsqueeze(0)  # [1,3,H,W]
                    rgb_gt_full   = prep_tensor_img(gt_image).unsqueeze(0)

                    rgb_pred = F.interpolate(rgb_pred_full, size=None, scale_factor=args.optimize_size , mode="bilinear", align_corners=False)
                    rgb_gt  = F.interpolate(rgb_gt_full,   size=None, scale_factor=args.optimize_size,  mode="bilinear", align_corners=False)

                    # 掩码缩放到同一分辨率（最近邻）
                    road_mask_opt = F.interpolate(road_mask, size=rgb_pred.shape[-2:], mode="nearest")
                    nonroad_mask_opt = F.interpolate(nonroad_mask, size=rgb_pred.shape[-2:], mode="nearest")

                    road_mask_rgb = road_mask_opt.expand(-1, 3, -1, -1)
                    nonroad_mask_rgb = nonroad_mask_opt.expand(-1, 3, -1, -1)

                    total_loss_region = 0.0
                    region_weights = {"road": 1.0, "nonroad": 1.0}

                    # 道路区域
                    for region, mask_rgb, style_targets in [
                        ("road", road_mask_rgb, style_targets_by_blocks_gradopt.get("road", None)),
                        ("nonroad", nonroad_mask_rgb, style_targets_by_blocks_gradopt.get("nonroad", None)),
                    ]:
                        if style_targets is None:
                            continue

                        rgb_pred_r = rgb_pred * mask_rgb
                        rgb_gt_r   = rgb_gt * mask_rgb

                        # Detach and re-require grad to avoid graph retention issues
                        # This prevents "backward through the graph a second time" error
                        rgb_pred_r_detach = rgb_pred_r.detach().requires_grad_(True)
                        rgb_gt_r_detach = rgb_gt_r.detach().requires_grad_(True)

                        vgg_blocks_content_img = VGG_BY_BLOCKS(vgg, rgb_gt_r_detach, style_layers,
                                                               content_layers = content_layers,
                                                               verbose_mode=False)

                        content_targets_by_blocks = vgg_blocks_content_img.compute_content_layer_by_blocks()

                        vgg_blocks_opt_img = VGG_BY_BLOCKS(vgg, rgb_pred_r_detach, style_layers,
                                               content_layers = content_layers,
                                               verbose_mode=False)

                        # 调试：检查输入数据
                        if iteration % 500 == 0:
                            print(f"[DEBUG] {region}: rgb_pred_r min={rgb_pred_r.min():.2f}, max={rgb_pred_r.max():.2f}")
                            print(f"[DEBUG] {region}: rgb_pred_r has_nan={torch.isnan(rgb_pred_r).any()}, has_inf={torch.isinf(rgb_pred_r).any()}")

                        loss_r = vgg_blocks_opt_img.global_content_plus_Gram_means_stds_loss_with_gradient(
                                                            style_targets, style_weights,
                                                            content_targets_by_blocks, content_weights)

                        # 调试：检查 style_targets
                        if iteration % 500 == 0:
                            G_targets, mu_targets, s_targets = style_targets
                            print(f"[DEBUG] {region}: G_targets[0] min={G_targets[0].min():.2f}, max={G_targets[0].max():.2f}")
                            print(f"[DEBUG] {region}: mu_targets[0] min={mu_targets[0].min():.2f}, max={mu_targets[0].max():.2f}")
                            print(f"[DEBUG] {region}: s_targets[0] min={s_targets[0].min():.2f}, max={s_targets[0].max():.2f}")
                            print(f"[DEBUG] {region}: loss_r before clamp={loss_r.item():.6f}")
                        # 检查 loss_r 是否为 NaN/Inf
                        if torch.isnan(loss_r) or torch.isinf(loss_r):
                            print(f"警告: {region} 区域的 loss_r 为 NaN/Inf，使用 0.0")
                            loss_r = torch.tensor(0.0, device=loss_r.device, requires_grad=True)
                        total_loss_region = total_loss_region + region_weights[region] * loss_r

                    denom = region_weights["road"] + region_weights["nonroad"]
                    # 防止除以零，如果 denom 为 0，则只使用 Ll1
                    if denom > 1e-8:
                        loss = total_loss_region / denom + Ll1
                    else:
                        loss = Ll1

                    # 调试：检查 loss
                    if iteration % 500 == 0:
                        print(f"[DEBUG] Iter {iteration} (optimize): total_loss_region={total_loss_region.item():.6f}, Ll1={Ll1.item():.6f}, loss={loss.item():.6f}")
                    
                    # 检查 loss 是否为 NaN，如果是则清零梯度并跳过 backward
                    if torch.isnan(loss) or torch.isinf(loss):
                        print(f"警告: 在第 {iteration} 次迭代时 loss 为 NaN/Inf，跳过 backward")
                        gaussians.optimizer.zero_grad(set_to_none=True)
                    else:
                        loss.backward()
        else:

             #SOS: Simultaneously Optimized Scales loss
             total_loss_scales = 0.0
             sum_weights_scales = numpy.sum(args.weight_images)

             for i_resize in range(len(args.resize_images) ):
                    scale_factor = args.resize_images[i_resize]
                    if scale_factor != 1:
                       image_s     = F.interpolate( image.unsqueeze(0),      size=None, scale_factor=scale_factor, mode="bilinear", align_corners=False).squeeze()
                       gt_image_s  = F.interpolate( gt_image.unsqueeze(0),   size=None, scale_factor=scale_factor, mode="bilinear", align_corners=False).squeeze()
                       road_mask_s    = F.interpolate(road_mask,    size=None, scale_factor=scale_factor, mode="nearest")
                       nonroad_mask_s = F.interpolate(nonroad_mask, size=None, scale_factor=scale_factor, mode="nearest")
                    else:
                       image_s = image
                       gt_image_s = gt_image
                       road_mask_s = road_mask
                       nonroad_mask_s = nonroad_mask

                    rgb_pred_full = prep_tensor_img(image_s).unsqueeze(0)
                    rgb_gt_full   = prep_tensor_img(gt_image_s).unsqueeze(0)

                    road_mask_rgb    = road_mask_s.expand(-1, 3, -1, -1)
                    nonroad_mask_rgb = nonroad_mask_s.expand(-1, 3, -1, -1)

                    loss_scale = 0.0
                    region_weights = {"road": 1.0, "nonroad": 1.0}

                    for region, mask_rgb, style_targets_scale in [
                        ("road",    road_mask_rgb,    style_targets_by_blocks_arr["road"][i_resize]),
                        ("nonroad", nonroad_mask_rgb, style_targets_by_blocks_arr["nonroad"][i_resize]),
                    ]:
                        rgb_pred_r = rgb_pred_full * mask_rgb
                        rgb_gt_r   = rgb_gt_full * mask_rgb

                        # Detach and re-require grad to avoid graph retention issues
                        rgb_pred_r_detach = rgb_pred_r.detach().requires_grad_(True)
                        rgb_gt_r_detach = rgb_gt_r.detach().requires_grad_(True)

                        vgg_blocks_content_img = VGG_BY_BLOCKS(vgg, rgb_gt_r_detach, style_layers,
                                                               content_layers = content_layers,
                                                               verbose_mode=False)
                        content_targets_by_blocks = vgg_blocks_content_img.compute_content_layer_by_blocks()

                        vgg_blocks_opt_img = VGG_BY_BLOCKS(vgg, rgb_pred_r_detach, style_layers,
                                               content_layers = content_layers,
                                               verbose_mode=False)

                        loss_hand_r = vgg_blocks_opt_img.global_content_plus_Gram_means_stds_loss_with_gradient(
                                                            style_targets_scale, style_weights,
                                                            content_targets_by_blocks, content_weights)
                        
                        # 检查 loss_hand_r 是否为 NaN/Inf
                        if torch.isnan(loss_hand_r) or torch.isinf(loss_hand_r):
                            print(f"警告: {region} 区域的 loss_hand_r 为 NaN/Inf，使用 0.0")
                            loss_hand_r = torch.tensor(0.0, device=loss_hand_r.device, requires_grad=True)

                        loss_scale = loss_scale + region_weights[region] * loss_hand_r

                    denom_region = region_weights["road"] + region_weights["nonroad"]
                    # 防止除以零
                    if denom_region > 1e-8:
                        loss_scale = loss_scale / denom_region
                    else:
                        loss_scale = torch.tensor(0.0, device=loss_scale.device)

                    total_loss_scales = total_loss_scales + args.weight_images[i_resize] * loss_scale

                    # 调试：检查 loss_scale 是否有问题
                    if iteration % 500 == 0 and i_resize == 0:
                        print(f"[DEBUG] Iter {iteration}, scale {scale_factor}: loss_scale={loss_scale.item():.6f}")

             # 防止除以零
             if sum_weights_scales > 1e-8:
                 loss = total_loss_scales / sum_weights_scales + Ll1
             else:
                 loss = Ll1

             # 调试：检查最终 loss
             if iteration % 500 == 0:
                 print(f"[DEBUG] Iter {iteration}: total_loss_scales={total_loss_scales.item():.6f}, Ll1={Ll1.item():.6f}, loss={loss.item():.6f}")
             
             # 检查 loss 是否为 NaN，如果是则清零梯度并跳过 backward
             if torch.isnan(loss) or torch.isinf(loss):
                 print(f"警告: 在第 {iteration} 次迭代时 loss 为 NaN/Inf，跳过 backward")
                 gaussians.optimizer.zero_grad(set_to_none=True)
             else:
                 loss.backward()

        iter_end.record()

        with torch.no_grad():
            # Progress bar
            ema_loss_for_log = 0.4 * loss.item() + 0.6 * ema_loss_for_log
            if iteration % 10 == 0:
                progress_bar.set_postfix({"Loss": f"{ema_loss_for_log:.{7}f}"})
                progress_bar.update(10)
            if iteration == opt.iterations:
                progress_bar.close()

            # Log and save
            training_report(tb_writer, iteration, Ll1, loss, l1_loss, iter_start.elapsed_time(iter_end), testing_iterations, scene, render, (pipe, background))
            if (iteration in saving_iterations):
                print("\n[ITER {}] Saving Gaussians".format(iteration))
                scene.save(iteration)

            # Optimizer step
            if iteration < opt.iterations:
                gaussians.optimizer.step()
                gaussians.optimizer.zero_grad(set_to_none = True)

            if (iteration in checkpoint_iterations):
                print("\n[ITER {}] Saving Checkpoint".format(iteration))
                torch.save((gaussians.capture(), iteration), scene.model_path + "/chkpnt" + str(iteration) + ".pth")



def prepare_output_and_logger(args):
    if not args.model_path:
        if os.getenv('OAR_JOB_ID'):
            unique_str=os.getenv('OAR_JOB_ID')
        else:
            unique_str = str(uuid.uuid4())
        args.model_path = os.path.join("./output/", unique_str[0:10])

    # Set up output folder
    print("Output folder: {}".format(args.model_path))
    os.makedirs(args.model_path, exist_ok = True)
    with open(os.path.join(args.model_path, "cfg_args"), 'w') as cfg_log_f:
        cfg_log_f.write(str(Namespace(**vars(args))))

    # Create Tensorboard writer
    tb_writer = None
    if TENSORBOARD_FOUND:
        tb_writer = SummaryWriter(args.model_path)
    else:
        print("Tensorboard not available: not logging progress")
    return tb_writer

def training_report(tb_writer, iteration, Ll1, loss, l1_loss, elapsed, testing_iterations, scene : Scene, renderFunc, renderArgs):
    if tb_writer:
        tb_writer.add_scalar('train_loss_patches/l1_loss', Ll1.item(), iteration)
        tb_writer.add_scalar('train_loss_patches/total_loss', loss.item(), iteration)
        tb_writer.add_scalar('iter_time', elapsed, iteration)

    # Report test and samples of training set
    if iteration in testing_iterations:
        torch.cuda.empty_cache()
        validation_configs = ({'name': 'test', 'cameras' : scene.getTestCameras()},
                              {'name': 'train', 'cameras' : [scene.getTrainCameras()[idx % len(scene.getTrainCameras())] for idx in range(5, 30, 5)]})

        for config in validation_configs:
            if config['cameras'] and len(config['cameras']) > 0:
                l1_test = 0.0
                psnr_test = 0.0
                for idx, viewpoint in enumerate(config['cameras']):
                    image = torch.clamp(renderFunc(viewpoint, scene.gaussians, *renderArgs)["render"], 0.0, 1.0)
                    gt_image = torch.clamp(viewpoint.original_image.to("cuda"), 0.0, 1.0)
                    if tb_writer and (idx < 5):
                        tb_writer.add_images(config['name'] + "_view_{}/render".format(viewpoint.image_name), image[None], global_step=iteration)
                        if iteration == testing_iterations[0]:
                            tb_writer.add_images(config['name'] + "_view_{}/ground_truth".format(viewpoint.image_name), gt_image[None], global_step=iteration)
                    l1_test += l1_loss(image, gt_image).mean().double()
                    psnr_test += psnr(image, gt_image).mean().double()
                psnr_test /= len(config['cameras'])
                l1_test /= len(config['cameras'])
                print("\n[ITER {}] Evaluating {}: L1 {} PSNR {}".format(iteration, config['name'], l1_test, psnr_test))
                if tb_writer:
                    tb_writer.add_scalar(config['name'] + '/loss_viewpoint - l1_loss', l1_test, iteration)
                    tb_writer.add_scalar(config['name'] + '/loss_viewpoint - psnr', psnr_test, iteration)

        if tb_writer:
            tb_writer.add_histogram("scene/opacity_histogram", scene.gaussians.get_opacity, iteration)
            tb_writer.add_scalar('total_points', scene.gaussians.get_xyz.shape[0], iteration)
        torch.cuda.empty_cache()


if __name__ == "__main__":
    # Set up command line argument parser

    parser = ArgumentParser(description="Training script parameters")
    lp = ModelParams(parser)
    op = OptimizationParams(parser)
    pp = PipelineParams(parser)
    parser.add_argument('--ip', type=str, default="127.0.0.1")
    parser.add_argument('--port', type=int, default=6009)
    parser.add_argument('--debug_from', type=int, default=-1)
    parser.add_argument('--detect_anomaly', action='store_true', default=False)
    parser.add_argument("--test_iterations", nargs="+", type=int, default=[])
    parser.add_argument("--save_iterations", nargs="+", type=int, default=[])
    parser.add_argument("--quiet", action="store_true")
    parser.add_argument("--checkpoint_iterations", nargs="+", type=int, default=[])
    parser.add_argument("--start_checkpoint", type=str,  required=True,  help="please provide the starting checkpoint file" )


    parser.add_argument("--style_img_road",      type=str,   default="dataset/styles/road_1.jpg")
    parser.add_argument("--style_img_nonroad",   type=str,   default="dataset/styles/road_2.jpg")
    parser.add_argument("--content_weights", type=float, default=10.0)

    parser.add_argument("--resize_images",   nargs="+", type=float,   default=[-1], help="factors of resizing images for optimisation ")  
    parser.add_argument("--weight_images",   nargs="+", type=float,   default=[1.0], help="weights for the loss of different resizing images")  
    parser.add_argument("--min_size_threshold", type=int,   default=511, help="minimun pix size of image for automatically scaling")  

    parser.add_argument("--optimize_size",      type=float, default=-1,  help="the minumum factor of resizing images for optimising training. <0 means using minimum one of resize_image")  
    parser.add_argument("--optimize_iteration", type=int,   default=10000, help="iteration step for optimising training, setting <=0 for ignore pre-optimisation")  


    args = parser.parse_args(sys.argv[1:])


    args.save_iterations.append(args.iterations)
    print("Optimizing " + args.model_path)

    args.checkpoint_iterations.append(args.iterations)

    # Initialize system state (RNG)
    safe_state(args.quiet)

    # Start GUI server, configure and run training
    network_gui.init(args.ip, args.port)
    torch.autograd.set_detect_anomaly(args.detect_anomaly)
    training(lp.extract(args), op.extract(args), pp.extract(args), args.test_iterations, args.save_iterations, args.checkpoint_iterations, args.start_checkpoint, args.debug_from, args.style_img_road, args.style_img_nonroad, args)

    # All done
    print("\nTraining complete.")


