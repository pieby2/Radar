"""
All-in-One Dataset Preparation Script
======================================
Combines all 6 preparation notebooks + enhanced radar into a single script.

Steps:
  1. Train/Val/Test split → data_split.tar
  2. Save camera images → images/
  3. Save camera intrinsic matrices → cam_matrix/
  4. Save radar point clouds (3-ch legacy) → radar/
  5. Save enhanced radar point clouds (6-ch) → radar_enhanced/
  6. Save lidar point clouds → lidar/
  7. Generate relative depth maps (Depth Anything) → relative_depth/

Usage (local):
    conda run -n radar_cam python prepare_dataset/prepare_all.py \
        --nuscenes_dir "Radar-camera-fusion-master" \
        --output_dir prepared_data \
        --version v1.0-mini

Usage (Kaggle):
    !pip install nuscenes-devkit pyquaternion
    !python prepare_all.py \
        --nuscenes_dir /kaggle/input/nuscenes-mini \
        --output_dir /kaggle/working/prepared_data \
        --version v1.0-mini

Usage (Colab):
    !pip install nuscenes-devkit pyquaternion
    !python prepare_all.py \
        --nuscenes_dir /content/nuscenes-mini \
        --output_dir /content/prepared_data \
        --version v1.0-mini

Note: Step 7 (Depth Anything) requires the Depth-Anything model.
      If not available, use --skip_depth to skip it and generate depth later.
"""

import os
from os.path import join
import sys
import glob
import argparse
import numpy as np

import torch
import torch.nn.functional as F
import cv2
import skimage.io as io

from nuscenes.nuscenes import NuScenes
from nuscenes.utils.data_classes import RadarPointCloud, LidarPointCloud
from nuscenes.utils.geometry_utils import view_points, transform_matrix
from pyquaternion import Quaternion
from tqdm import tqdm


# ============================================================
#  NuScenes RadarPointCloud channel mapping
# ============================================================
# [0] x, [1] y, [2] z, [3] dyn_prop, [4] id,
# [5] rcs, [6] vx, [7] vy, [8] vx_comp, [9] vy_comp,
# [10-17] various flags
IDX_X, IDX_Y, IDX_Z = 0, 1, 2
IDX_RCS = 5
IDX_VX_COMP = 8
IDX_VY_COMP = 9
ENHANCED_CHANNELS = [IDX_X, IDX_Y, IDX_Z, IDX_RCS, IDX_VX_COMP, IDX_VY_COMP]


def parse_args():
    parser = argparse.ArgumentParser(
        description='All-in-one NuScenes dataset preparation for Radar-Camera Fusion')
    parser.add_argument('--nuscenes_dir', type=str, required=True,
                        help='Path to NuScenes dataset root (contains samples/, v1.0-mini/, etc.)')
    parser.add_argument('--output_dir', type=str, required=True,
                        help='Output directory for prepared data')
    parser.add_argument('--version', type=str, default='v1.0-mini',
                        choices=['v1.0-mini', 'v1.0-trainval'],
                        help='NuScenes dataset version')
    parser.add_argument('--train_ratio', type=float, default=0.8)
    parser.add_argument('--val_ratio', type=float, default=0.1)
    parser.add_argument('--test_ratio', type=float, default=0.1)
    parser.add_argument('--skip_depth', action='store_true',
                        help='Skip Depth Anything relative depth generation (step 7)')
    parser.add_argument('--depth_encoder', type=str, default='vitb',
                        choices=['vits', 'vitb', 'vitl'],
                        help='Depth Anything encoder size')
    parser.add_argument('--steps', type=str, default='all',
                        help='Comma-separated steps to run (e.g. "1,4,5") or "all"')
    return parser.parse_args()


def clean_dir(dirpath):
    """Remove all files in a directory."""
    os.makedirs(dirpath, exist_ok=True)
    f_list = glob.glob(join(dirpath, '*'))
    for f in f_list:
        os.remove(f)
    if f_list:
        print(f'  Removed {len(f_list)} old files from {os.path.basename(dirpath)}/')


def transform_pointcloud(nusc, pc, sensor_sample, cam):
    """
    Transform a point cloud from sensor frame to camera frame.
    
    Steps:
      1. Sensor frame → ego vehicle frame (sensor timestamp)
      2. Ego frame → global frame
      3. Global frame → ego frame (camera timestamp)
      4. Ego frame → camera frame
    """
    # Step 1: Sensor → ego (at sensor timestamp)
    cs_record = nusc.get('calibrated_sensor', sensor_sample['calibrated_sensor_token'])
    pc.rotate(Quaternion(cs_record['rotation']).rotation_matrix)
    pc.translate(np.array(cs_record['translation']))

    # Step 2: Ego → global
    poserecord = nusc.get('ego_pose', sensor_sample['ego_pose_token'])
    pc.rotate(Quaternion(poserecord['rotation']).rotation_matrix)
    pc.translate(np.array(poserecord['translation']))

    # Step 3: Global → ego (at camera timestamp)
    poserecord = nusc.get('ego_pose', cam['ego_pose_token'])
    pc.translate(-np.array(poserecord['translation']))
    pc.rotate(Quaternion(poserecord['rotation']).rotation_matrix.T)

    # Step 4: Ego → camera
    cs_record = nusc.get('calibrated_sensor', cam['calibrated_sensor_token'])
    pc.translate(-np.array(cs_record['translation']))
    pc.rotate(Quaternion(cs_record['rotation']).rotation_matrix.T)

    return pc


# ============================================================
#  Step 1: Train/Val/Test Split
# ============================================================
def step1_train_test_split(nusc, output_dir, train_ratio, val_ratio):
    print(f'\n{"="*60}')
    print(f'  Step 1: Train/Val/Test Split')
    print(f'{"="*60}')

    # Collect all scenes
    nuscenes_scenes = [scene['token'] for scene in nusc.scene]
    np.random.seed(42)  # Fixed seed for reproducibility
    np.random.shuffle(nuscenes_scenes)

    # Split scenes
    n_train = int(round(len(nuscenes_scenes) * train_ratio))
    n_val = int(round(len(nuscenes_scenes) * val_ratio))

    train_scenes = nuscenes_scenes[:n_train]
    val_scenes = nuscenes_scenes[n_train:n_train + n_val]
    test_scenes = nuscenes_scenes[n_train + n_val:]

    # Map samples to splits
    train_idx, val_idx, test_idx = [], [], []
    idx_to_token = {}

    for idx, sample in enumerate(nusc.sample):
        if sample['scene_token'] in train_scenes:
            train_idx.append(idx)
        elif sample['scene_token'] in val_scenes:
            val_idx.append(idx)
        elif sample['scene_token'] in test_scenes:
            test_idx.append(idx)
        idx_to_token[idx] = sample['token']

    all_idx = train_idx + val_idx + test_idx

    print(f'  Total scenes: {len(nuscenes_scenes)}')
    print(f'  Train: {len(train_idx)} samples ({len(train_scenes)} scenes)')
    print(f'  Val:   {len(val_idx)} samples ({len(val_scenes)} scenes)')
    print(f'  Test:  {len(test_idx)} samples ({len(test_scenes)} scenes)')

    # Save
    data_split = {
        'all_indices': all_idx,
        'train_sample_indices': train_idx,
        'val_sample_indices': val_idx,
        'test_sample_indices': test_idx,
    }
    torch.save(data_split, join(output_dir, 'data_split.tar'))
    torch.save(idx_to_token, join(output_dir, 'idx_to_token.tar'))
    print(f'  ✓ Saved data_split.tar ({len(all_idx)} total samples)')
    return all_idx


# ============================================================
#  Step 2: Save Camera Images
# ============================================================
def step2_save_images(nusc, output_dir, sample_indices):
    print(f'\n{"="*60}')
    print(f'  Step 2: Save Camera Images')
    print(f'{"="*60}')

    dir_out = join(output_dir, 'images')
    clean_dir(dir_out)

    for sample_idx in tqdm(sample_indices, desc='  Saving images'):
        cam_token = nusc.sample[sample_idx]['data']['CAM_FRONT']
        cam_data = nusc.get('sample_data', cam_token)
        cam_path = join(nusc.dataroot, cam_data['filename'])

        im = io.imread(cam_path).astype('uint8')
        io.imsave(join(dir_out, '%05d_im.jpg' % sample_idx), im)

    print(f'  ✓ Saved {len(sample_indices)} images')


# ============================================================
#  Step 3: Save Camera Matrices
# ============================================================
def step3_save_cam_matrices(nusc, output_dir, sample_indices):
    print(f'\n{"="*60}')
    print(f'  Step 3: Save Camera Intrinsic Matrices')
    print(f'{"="*60}')

    dir_out = join(output_dir, 'cam_matrix')
    clean_dir(dir_out)

    for sample_idx in tqdm(sample_indices, desc='  Saving matrices'):
        cam_token = nusc.sample[sample_idx]['data']['CAM_FRONT']
        cam_data = nusc.get('sample_data', cam_token)
        cs_rec = nusc.get('calibrated_sensor', cam_data['calibrated_sensor_token'])
        K = np.array(cs_rec['camera_intrinsic'])
        np.savez(join(dir_out, '%05d_cam_matrix.npz' % sample_idx), K=K)

    print(f'  ✓ Saved {len(sample_indices)} camera matrices')


# ============================================================
#  Step 4: Save Radar Point Clouds (3-ch legacy)
# ============================================================
def step4_save_radar(nusc, output_dir, sample_indices):
    print(f'\n{"="*60}')
    print(f'  Step 4: Save Radar Point Clouds (3-channel: x, y, z)')
    print(f'{"="*60}')

    dir_out = join(output_dir, 'radar')
    clean_dir(dir_out)

    for sample_idx in tqdm(sample_indices, desc='  Saving radar (3ch)'):
        sample_rec = nusc.sample[sample_idx]
        radar_token = sample_rec['data']['RADAR_FRONT']
        radar_sample = nusc.get('sample_data', radar_token)

        pcl_path = os.path.join(nusc.dataroot, radar_sample['filename'])
        RadarPointCloud.disable_filters()
        pc = RadarPointCloud.from_file(pcl_path)

        cam_token = sample_rec['data']['CAM_FRONT']
        cam = nusc.get('sample_data', cam_token)

        pc = transform_pointcloud(nusc, pc, radar_sample, cam)
        np.save(join(dir_out, '%05d_radar_pc' % sample_idx), pc.points[:3, :])

    print(f'  ✓ Saved {len(sample_indices)} radar files (3-channel)')


# ============================================================
#  Step 5: Save Enhanced Radar Point Clouds (6-ch)
# ============================================================
def step5_save_radar_enhanced(nusc, output_dir, sample_indices):
    print(f'\n{"="*60}')
    print(f'  Step 5: Save Enhanced Radar Point Clouds (6-channel)')
    print(f'  Channels: [x, y, z, rcs, vx_comp, vy_comp]')
    print(f'{"="*60}')

    dir_out = join(output_dir, 'radar_enhanced')
    clean_dir(dir_out)

    for sample_idx in tqdm(sample_indices, desc='  Saving radar (6ch)'):
        sample_rec = nusc.sample[sample_idx]
        radar_token = sample_rec['data']['RADAR_FRONT']
        radar_sample = nusc.get('sample_data', radar_token)

        pcl_path = os.path.join(nusc.dataroot, radar_sample['filename'])
        RadarPointCloud.disable_filters()
        pc = RadarPointCloud.from_file(pcl_path)

        cam_token = sample_rec['data']['CAM_FRONT']
        cam = nusc.get('sample_data', cam_token)

        pc = transform_pointcloud(nusc, pc, radar_sample, cam)

        # Save 6 channels: [x, y, z, rcs, vx_comp, vy_comp]
        enhanced = pc.points[ENHANCED_CHANNELS, :]
        np.save(join(dir_out, '%05d_radar_pc' % sample_idx), enhanced)

    # Print stats from last sample
    print(f'  ✓ Saved {len(sample_indices)} enhanced radar files (6-channel)')
    print(f'  Last sample stats:')
    print(f'    Shape:      {enhanced.shape}')
    print(f'    RCS range:  [{enhanced[3].min():.1f}, {enhanced[3].max():.1f}] dBsm')
    print(f'    vx range:   [{enhanced[4].min():.2f}, {enhanced[4].max():.2f}] m/s')
    print(f'    vy range:   [{enhanced[5].min():.2f}, {enhanced[5].max():.2f}] m/s')


# ============================================================
#  Step 6: Save Lidar Point Clouds
# ============================================================
def step6_save_lidar(nusc, output_dir, sample_indices):
    print(f'\n{"="*60}')
    print(f'  Step 6: Save Lidar Point Clouds (Ground Truth)')
    print(f'{"="*60}')

    dir_out = join(output_dir, 'lidar')
    clean_dir(dir_out)

    for sample_idx in tqdm(sample_indices, desc='  Saving lidar'):
        sample_rec = nusc.sample[sample_idx]
        lidar_token = sample_rec['data']['LIDAR_TOP']
        lidar_sample = nusc.get('sample_data', lidar_token)

        pcl_path = os.path.join(nusc.dataroot, lidar_sample['filename'])
        pc = LidarPointCloud.from_file(pcl_path)

        cam_token = sample_rec['data']['CAM_FRONT']
        cam = nusc.get('sample_data', cam_token)

        pc = transform_pointcloud(nusc, pc, lidar_sample, cam)
        np.save(join(dir_out, '%05d_lidar_pc' % sample_idx), pc.points[:3, :])

    print(f'  ✓ Saved {len(sample_indices)} lidar files')


# ============================================================
#  Step 7: Generate Relative Depth Maps (Depth Anything)
# ============================================================
def step7_save_relative_depth(output_dir, sample_indices, encoder='vitb'):
    print(f'\n{"="*60}')
    print(f'  Step 7: Generate Relative Depth Maps (Depth Anything)')
    print(f'  Encoder: {encoder}')
    print(f'{"="*60}')

    # Try to import Depth Anything
    try:
        # Try the HuggingFace transformers approach first (easiest on Kaggle/Colab)
        from transformers import pipeline
        print('  Using HuggingFace Transformers pipeline...')
        use_hf = True
    except ImportError:
        use_hf = False

    if not use_hf:
        # Try the original Depth-Anything repo approach
        depth_anything_path = join(os.path.dirname(__file__), 'Depth-Anything')
        if os.path.exists(depth_anything_path) and os.listdir(depth_anything_path):
            sys.path.insert(0, depth_anything_path)
            try:
                from depth_anything.dpt import DepthAnything
                from depth_anything.util.transform import Resize, NormalizeImage, PrepareForNet
                from torchvision.transforms import Compose
                use_local = True
            except ImportError:
                use_local = False
        else:
            use_local = False

    if not use_hf and not use_local:
        print('  ✗ Depth Anything not available!')
        print('    Option 1: pip install transformers  (for HuggingFace pipeline)')
        print('    Option 2: Clone Depth-Anything into prepare_dataset/Depth-Anything/')
        print('    Skipping this step. Run it separately later.')
        return

    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f'  Device: {device}')

    dir_images = join(output_dir, 'images')
    dir_depth = join(output_dir, 'relative_depth')
    dir_depth_png = join(output_dir, 'relative_depth_png')
    clean_dir(dir_depth)
    clean_dir(dir_depth_png)

    if use_hf:
        # HuggingFace approach — simplest, auto-downloads model
        model_name = f'LiheYoung/depth-anything-base-hf'
        if encoder == 'vits':
            model_name = 'LiheYoung/depth-anything-small-hf'
        elif encoder == 'vitl':
            model_name = 'LiheYoung/depth-anything-large-hf'

        pipe = pipeline(task='depth-estimation', model=model_name, device=device)

        for sample_idx in tqdm(sample_indices, desc='  Generating depth'):
            img_path = join(dir_images, '%05d_im.jpg' % sample_idx)
            if not os.path.exists(img_path):
                continue

            from PIL import Image
            image = Image.open(img_path)
            result = pipe(image)
            depth_map = np.array(result['depth']).astype(np.float32)

            # Normalize to [0, 1]
            depth_map = (depth_map - depth_map.min()) / (depth_map.max() - depth_map.min() + 1e-8)

            np.save(join(dir_depth, '%05d_rel_depth' % sample_idx), depth_map)

            depth_png = cv2.applyColorMap((depth_map * 255.0).astype(np.uint8), cv2.COLORMAP_INFERNO)
            cv2.imwrite(join(dir_depth_png, '%05d_rel_depth.png' % sample_idx), depth_png)

    else:
        # Original Depth-Anything repo approach
        original_cwd = os.getcwd()
        os.chdir(depth_anything_path)
        depth_anything = DepthAnything.from_pretrained(
            'LiheYoung/depth_anything_{}14'.format(encoder)
        ).to(device).eval()
        os.chdir(original_cwd)

        total_params = sum(p.numel() for p in depth_anything.parameters())
        print(f'  Model params: {total_params / 1e6:.2f}M')

        transform = Compose([
            Resize(width=518, height=518, resize_target=False, keep_aspect_ratio=True,
                   ensure_multiple_of=14, resize_method='lower_bound',
                   image_interpolation_method=cv2.INTER_CUBIC),
            NormalizeImage(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
            PrepareForNet(),
        ])

        for sample_idx in tqdm(sample_indices, desc='  Generating depth'):
            img_path = join(dir_images, '%05d_im.jpg' % sample_idx)
            if not os.path.exists(img_path):
                continue

            raw_image = cv2.imread(img_path)
            image = cv2.cvtColor(raw_image, cv2.COLOR_BGR2RGB) / 255.0
            h, w = image.shape[:2]

            image_t = transform({'image': image})['image']
            image_t = torch.from_numpy(image_t).unsqueeze(0).to(device)

            with torch.no_grad():
                depth = depth_anything(image_t)

            depth = F.interpolate(depth[None], (h, w), mode='bilinear', align_corners=False)[0, 0]
            depth = (depth - depth.min()) / (depth.max() - depth.min())
            depth = depth.cpu().numpy()

            np.save(join(dir_depth, '%05d_rel_depth' % sample_idx), depth)

            depth_png = cv2.applyColorMap((depth * 255.0).astype(np.uint8), cv2.COLORMAP_INFERNO)
            cv2.imwrite(join(dir_depth_png, '%05d_rel_depth.png' % sample_idx), depth_png)

    print(f'  ✓ Generated {len(sample_indices)} relative depth maps')


# ============================================================
#  Main
# ============================================================
def main():
    args = parse_args()

    # Parse which steps to run
    if args.steps == 'all':
        steps = [1, 2, 3, 4, 5, 6, 7]
    else:
        steps = [int(s.strip()) for s in args.steps.split(',')]

    if args.skip_depth and 7 in steps:
        steps.remove(7)

    print(f'\n{"="*60}')
    print(f'  Radar-Camera Fusion — Dataset Preparation')
    print(f'{"="*60}')
    print(f'  NuScenes dir:  {args.nuscenes_dir}')
    print(f'  Output dir:    {args.output_dir}')
    print(f'  Version:       {args.version}')
    print(f'  Steps to run:  {steps}')
    print(f'{"="*60}')

    # Create output directory
    os.makedirs(args.output_dir, exist_ok=True)

    # Load NuScenes
    print(f'\n  Loading NuScenes {args.version}...')
    nusc = NuScenes(version=args.version, dataroot=args.nuscenes_dir, verbose=False)
    print(f'  Loaded: {len(nusc.scene)} scenes, {len(nusc.sample)} samples')

    # Step 1
    if 1 in steps:
        all_indices = step1_train_test_split(nusc, args.output_dir, args.train_ratio, args.val_ratio)
    else:
        # Load existing split
        all_indices = torch.load(join(args.output_dir, 'data_split.tar'))['all_indices']
        print(f'\n  Loaded existing split: {len(all_indices)} samples')

    # Step 2
    if 2 in steps:
        step2_save_images(nusc, args.output_dir, all_indices)

    # Step 3
    if 3 in steps:
        step3_save_cam_matrices(nusc, args.output_dir, all_indices)

    # Step 4
    if 4 in steps:
        step4_save_radar(nusc, args.output_dir, all_indices)

    # Step 5
    if 5 in steps:
        step5_save_radar_enhanced(nusc, args.output_dir, all_indices)

    # Step 6
    if 6 in steps:
        step6_save_lidar(nusc, args.output_dir, all_indices)

    # Step 7
    if 7 in steps:
        step7_save_relative_depth(args.output_dir, all_indices, args.depth_encoder)

    # Summary
    print(f'\n{"="*60}')
    print(f'  ✓ Dataset Preparation Complete!')
    print(f'{"="*60}')
    print(f'  Output: {args.output_dir}')

    # List what was created
    for subdir in ['images', 'cam_matrix', 'radar', 'radar_enhanced', 'lidar',
                    'relative_depth', 'relative_depth_png']:
        path = join(args.output_dir, subdir)
        if os.path.exists(path):
            n_files = len(glob.glob(join(path, '*')))
            print(f'    {subdir}/: {n_files} files')

    split_path = join(args.output_dir, 'data_split.tar')
    if os.path.exists(split_path):
        split = torch.load(split_path)
        print(f'\n  Split: train={len(split["train_sample_indices"])}, '
              f'val={len(split["val_sample_indices"])}, '
              f'test={len(split["test_sample_indices"])}')

    print(f'\n  Next: Run training with:')
    print(f'    python algorithm/train.py --data_dir {args.output_dir}')
    print()


if __name__ == '__main__':
    main()
