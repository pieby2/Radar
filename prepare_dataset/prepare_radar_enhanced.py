"""
Enhanced Radar Data Preparation for NuScenes
=============================================
Saves 6-channel radar point clouds: [x, y, z, rcs, vx_comp, vy_comp]

NuScenes RadarPointCloud has 18 channels:
  [0]  x                 → spatial position
  [1]  y                 → spatial position  
  [2]  z                 → depth (distance from sensor)
  [3]  dyn_prop          → dynamic property (skip)
  [4]  id                → point ID (skip)
  [5]  rcs               → Radar Cross Section (signal strength in dBsm)
  [6]  vx                → velocity x, raw (skip — use compensated)
  [7]  vy                → velocity y, raw (skip — use compensated)
  [8]  vx_comp           → velocity x, ego-motion compensated
  [9]  vy_comp           → velocity y, ego-motion compensated
  [10] is_quality_valid  → skip
  [11-17] ...            → ambiguity flags, etc. (skip)

Usage:
    python prepare_radar_enhanced.py --data_dir /path/to/prepared_data \\
                                      --nuscenes_dir /path/to/nuscenes \\
                                      --version v1.0-mini
                                      
For Kaggle/Colab:
    python prepare_radar_enhanced.py --data_dir /kaggle/working/dataset \\
                                      --nuscenes_dir /kaggle/input/nuscenes \\
                                      --version v1.0-trainval
"""

import os
from os.path import join
import numpy as np
import argparse
import glob

import torch
from nuscenes.nuscenes import NuScenes
from nuscenes.utils.data_classes import RadarPointCloud
from nuscenes.utils.geometry_utils import view_points, transform_matrix
from pyquaternion import Quaternion
from tqdm import tqdm


# Channel indices in NuScenes RadarPointCloud
IDX_X = 0
IDX_Y = 1
IDX_Z = 2
IDX_RCS = 5
IDX_VX_COMP = 8
IDX_VY_COMP = 9

# Channels to extract: [x, y, z, rcs, vx_comp, vy_comp]
CHANNELS_TO_SAVE = [IDX_X, IDX_Y, IDX_Z, IDX_RCS, IDX_VX_COMP, IDX_VY_COMP]


def prepare_enhanced_radar(data_dir, nuscenes_dir, version, save_3ch_also=True):
    """
    Extract and save enhanced 6-channel radar point clouds.
    
    Args:
        data_dir:       Path to the prepared dataset directory (contains data_split.tar)
        nuscenes_dir:   Path to the NuScenes dataset root
        version:        NuScenes version string (e.g., 'v1.0-mini', 'v1.0-trainval')
        save_3ch_also:  If True, also save the legacy 3-channel files for backward compatibility
    """
    print(f"Loading NuScenes {version} from {nuscenes_dir}...")
    nusc = NuScenes(version, dataroot=nuscenes_dir, verbose=False)
    
    # Create output directories
    dir_radar_enhanced = join(data_dir, 'radar_enhanced')
    os.makedirs(dir_radar_enhanced, exist_ok=True)
    
    if save_3ch_also:
        dir_radar = join(data_dir, 'radar')
        os.makedirs(dir_radar, exist_ok=True)
    
    # Clean existing enhanced files
    f_list = glob.glob(join(dir_radar_enhanced, '*'))
    for f in f_list:
        os.remove(f)
    print(f'Removed {len(f_list)} old files from enhanced radar folder')
    
    # Load sample indices
    sample_indices = torch.load(join(data_dir, 'data_split.tar'))['all_indices']
    N_total = len(sample_indices)
    print(f'Total samples to process: {N_total}')
    
    for sample_idx in tqdm(sample_indices, desc="Processing radar data"):
        sample_rec = nusc.sample[sample_idx]
        radar_token = sample_rec['data']['RADAR_FRONT']
        radar_sample = nusc.get('sample_data', radar_token)
        
        # Load full radar point cloud (18 channels)
        pcl_path = os.path.join(nusc.dataroot, radar_sample['filename'])
        RadarPointCloud.disable_filters()
        pc = RadarPointCloud.from_file(pcl_path)
        
        # Get camera data for coordinate transformation
        cam_token = nusc.sample[sample_idx]['data']['CAM_FRONT']
        cam = nusc.get('sample_data', cam_token)
        
        # --- Coordinate Transformation Pipeline ---
        # We need to transform spatial coords (x,y,z) but preserve 
        # velocity/RCS as-is since they're measurement properties
        
        # Step 1: Radar frame → ego vehicle frame (at radar timestamp)
        cs_record = nusc.get('calibrated_sensor', radar_sample['calibrated_sensor_token'])
        pc.rotate(Quaternion(cs_record['rotation']).rotation_matrix)
        pc.translate(np.array(cs_record['translation']))
        
        # Step 2: Ego frame → global frame
        poserecord = nusc.get('ego_pose', radar_sample['ego_pose_token'])
        pc.rotate(Quaternion(poserecord['rotation']).rotation_matrix)
        pc.translate(np.array(poserecord['translation']))
        
        # Step 3: Global frame → ego frame (at camera timestamp)
        poserecord = nusc.get('ego_pose', cam['ego_pose_token'])
        pc.translate(-np.array(poserecord['translation']))
        pc.rotate(Quaternion(poserecord['rotation']).rotation_matrix.T)
        
        # Step 4: Ego frame → camera frame
        cs_record = nusc.get('calibrated_sensor', cam['calibrated_sensor_token'])
        pc.translate(-np.array(cs_record['translation']))
        pc.rotate(Quaternion(cs_record['rotation']).rotation_matrix.T)
        
        # Save enhanced 6-channel: [x, y, z, rcs, vx_comp, vy_comp]
        enhanced_points = pc.points[CHANNELS_TO_SAVE, :]
        np.save(join(dir_radar_enhanced, '%05d_radar_pc' % sample_idx), enhanced_points)
        
        # Also save legacy 3-channel for backward compatibility
        if save_3ch_also:
            np.save(join(dir_radar, '%05d_radar_pc' % sample_idx), pc.points[:3, :])
    
    print(f"\nDone! Saved {N_total} enhanced radar files to {dir_radar_enhanced}")
    print(f"Each file has shape: (6, N) = [x, y, z, rcs, vx_comp, vy_comp]")
    
    # Print statistics from last sample as sanity check
    print(f"\nSample stats from last file:")
    print(f"  Shape: {enhanced_points.shape}")
    print(f"  RCS range:    [{enhanced_points[3].min():.1f}, {enhanced_points[3].max():.1f}] dBsm")
    print(f"  vx_comp range: [{enhanced_points[4].min():.2f}, {enhanced_points[4].max():.2f}] m/s")
    print(f"  vy_comp range: [{enhanced_points[5].min():.2f}, {enhanced_points[5].max():.2f}] m/s")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Prepare enhanced radar data from NuScenes')
    parser.add_argument('--data_dir', type=str, required=True,
                        help='Path to prepared dataset directory (contains data_split.tar)')
    parser.add_argument('--nuscenes_dir', type=str, required=True,
                        help='Path to NuScenes dataset root')
    parser.add_argument('--version', type=str, default='v1.0-mini',
                        help='NuScenes version (v1.0-mini, v1.0-trainval)')
    parser.add_argument('--no_legacy', action='store_true',
                        help='Skip saving legacy 3-channel files')
    
    args = parser.parse_args()
    prepare_enhanced_radar(
        data_dir=args.data_dir,
        nuscenes_dir=args.nuscenes_dir,
        version=args.version,
        save_3ch_also=not args.no_legacy
    )
