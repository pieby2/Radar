import os
import torch
import numpy as np
import matplotlib.pyplot as plt
from skimage.transform import resize
from nuscenes.utils.geometry_utils import view_points
import copy
import cv2
import glob
from model import RadarCamModel

W_ORIGINAL = 1600
H_ORIGINAL = 900
W_NN = 800
H_NN = 450
NUMBER_RADAR_POINTS = 100
MIN_DIST = 0.0
MAX_DIST = 50.0

RADAR_CHANNELS_ENCODER = [64, 128, 256, 432] 
UNET_CHANNELS_IMG = [2, 4, 8, 12, 16, 24, 32, 48] 
UNET_CHANNELS_RADAR = 24

def run_inference():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("Using device: ", device)

    model = RadarCamModel(RADAR_CHANNELS_ENCODER, UNET_CHANNELS_IMG, UNET_CHANNELS_RADAR, radar_input_features=3, fusion_type='concat').to(device)
    model.eval()

    models = glob.glob("../ablation_results/concat_3feat_*/best_model.pth")
    if not models:
        print("No best_model.pth found for concat_3feat")
        return
    models.sort()
    MODEL_PATH = models[-1]
    print("Loading model:", MODEL_PATH)

    model.load_state_dict(torch.load(MODEL_PATH, map_location=device))

    test_samples = ["00000", "00100", "00200", "00300", "00400"]
    out_dir = "../inference_results"
    os.makedirs(out_dir, exist_ok=True)

    for S in test_samples:
        print(f"Processing sample {S}...")
        PATH_IMAGE = f"../test_data/{S}_im.jpg"
        PATH_RELATIVE_DEPTHMAP = f"../prepared_data/relative_depth/{S}_rel_depth.npy"
        PATH_RADAR = f"../test_data/{S}_radar_pc.txt"
        PATH_LIDAR = f"../test_data/{S}_lidar_pc.txt"
        PATH_CAM_MATRIX = f"../test_data/{S}_cam_matrix.txt"
        
        if not os.path.exists(PATH_IMAGE) or not os.path.exists(PATH_RELATIVE_DEPTHMAP):
            print(f"Skipping {S}, files missing.")
            continue
            
        rel_depth = np.load(PATH_RELATIVE_DEPTHMAP)
        radar = np.loadtxt(PATH_RADAR)
        lidar = np.loadtxt(PATH_LIDAR)
        K = np.loadtxt(PATH_CAM_MATRIX)

        # Adapt data
        rel_depth = resize(rel_depth, (H_NN, W_NN), order=1, preserve_range=True, anti_aliasing=False)
        rel_depth = 1 - rel_depth

        scale_factor_w = W_NN / W_ORIGINAL
        scale_factor_h = H_NN / H_ORIGINAL
        K[0][0] *= scale_factor_w
        K[1][1] *= scale_factor_h
        K[0][2] *= scale_factor_w
        K[1][2] *= scale_factor_h

        is_radar = True
        for pc in [radar, lidar]:
            depths = pc[2, :]
            points = view_points(pc, K, normalize=True)
            points[2, :] = depths
            
            mask = np.ones(depths.shape[0], dtype=bool)
            mask = np.logical_and(mask, depths > MIN_DIST)
            mask = np.logical_and(mask, depths < MAX_DIST)
            mask = np.logical_and(mask, points[0, :] > 1)
            mask = np.logical_and(mask, points[0, :] < W_NN - 1)
            mask = np.logical_and(mask, points[1, :] > 1)
            mask = np.logical_and(mask, points[1, :] < H_NN - 1)
            points = points[:, mask]

            if is_radar:
                radar_projected = copy.deepcopy(points)
                points[0,:] /= W_NN
                points[1,:] /= H_NN
                points[2, :] = (points[2, :] - MIN_DIST) / (MAX_DIST - MIN_DIST)
                
                # keep only 3 features for concat_3feat
                radar_adapted = points[:3, :]
                is_radar = False
            else:
                lidar_projected = copy.deepcopy(points)

        num_points = radar_adapted.shape[1]
        if num_points >= NUMBER_RADAR_POINTS:
            selected_indices = np.random.choice(num_points, size=NUMBER_RADAR_POINTS, replace=False)
            radar_adapted = radar_adapted[:, selected_indices]
        else:
            selected_indices = np.random.choice(num_points, size=NUMBER_RADAR_POINTS - num_points, replace=True)
            radar_adapted = np.hstack([radar_adapted, radar_adapted[:, selected_indices]])

        with torch.no_grad():
            rel_depth_torch = torch.from_numpy(rel_depth).to(device, dtype=torch.float)
            radar_adapted_torch = torch.from_numpy(radar_adapted).to(device, dtype=torch.float)
            
            rel_depth_torch = rel_depth_torch.unsqueeze(0).unsqueeze(0)
            radar_adapted_torch = radar_adapted_torch.unsqueeze(0)
            
            output = model(rel_depth_torch, radar_adapted_torch)
            output_cpu = output.cpu().squeeze()
            output_cpu = output_cpu * (MAX_DIST - MIN_DIST) + MIN_DIST

        # Plot
        fig, axes = plt.subplots(1, 4, figsize=(20, 5))

        img = cv2.imread(PATH_IMAGE)
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        img_resized = cv2.resize(img, (W_NN, H_NN))
        axes[0].imshow(img_resized)
        axes[0].set_title('RGB Image')
        axes[0].axis('off')

        axes[1].imshow(rel_depth, cmap='jet')
        axes[1].set_title('Relative Depth (Camera Only)')
        axes[1].axis('off')

        im3 = axes[2].imshow(output_cpu.numpy(), cmap='jet', vmin=MIN_DIST, vmax=MAX_DIST)
        axes[2].set_title('Predicted Depth (Fusion)')
        axes[2].axis('off')

        axes[3].imshow(np.zeros_like(rel_depth), cmap='gray')
        sc = axes[3].scatter(lidar_projected[0, :], lidar_projected[1, :], c=lidar_projected[2, :], s=1, cmap='jet', vmin=MIN_DIST, vmax=MAX_DIST)
        axes[3].set_xlim(0, W_NN)
        axes[3].set_ylim(H_NN, 0)
        axes[3].set_title('Lidar Ground Truth')
        axes[3].axis('off')

        plt.tight_layout()
        out_file = os.path.join(out_dir, f"{S}_inference.png")
        plt.savefig(out_file, dpi=150, bbox_inches='tight')
        plt.close()
        print(f"Saved {out_file}")

if __name__ == '__main__':
    run_inference()
