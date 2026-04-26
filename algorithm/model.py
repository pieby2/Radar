import torch
import torch.nn as nn
import torch.nn.functional as F
import math


class RadarEncoder(nn.Module):
    """
    Encodes sparse radar point clouds using 1D convolutions.
    
    Supports configurable input features:
      - 3 features: (x, y, z) — legacy mode
      - 6 features: (x, y, z, rcs, vx_comp, vy_comp) — enhanced mode
    """
    def __init__(self, channels_conv, in_features=3):
        super(RadarEncoder, self).__init__()
        self.channels_conv = channels_conv
        self.in_features = in_features
        self.conv_list = nn.ModuleList()
        self.batchnorm_list = nn.ModuleList()
        
        self.conv_list.append(nn.Conv1d(in_features, channels_conv[0], kernel_size=1))
        for i in range(len(self.channels_conv)-1):
            self.conv_list.append(nn.Conv1d(channels_conv[i], channels_conv[i+1], kernel_size=1))
            self.batchnorm_list.append(nn.BatchNorm1d(channels_conv[i]))
            
    def forward(self, x):
        for i in range(len(self.channels_conv)-1):
            x = self.batchnorm_list[i](F.relu(self.conv_list[i](x)))
        x = self.conv_list[-1](x)
        x = torch.mean(x, dim=2)
        return x

    
class CrossAttentionFusion(nn.Module):
    """
    Cross-Attention Fusion Module
    =============================
    Replaces simple concatenation with learned attention-based fusion.
    
    The camera features act as QUERIES — asking "what radar information 
    is relevant to each spatial location?"
    
    The radar features act as KEYS and VALUES — providing the information
    that the camera queries.
    
    A residual connection ensures the model can fall back to camera-only
    features when radar data is uninformative.
    
    Architecture:
        Camera features: (B, C_cam, H, W) → flatten → Q
        Radar features:  (B, C_radar)      → expand  → K, V
        MultiheadAttention(Q, K, V) → reshape → residual add → output
    """
    def __init__(self, cam_channels, radar_channels, num_heads=4, dropout=0.1):
        super(CrossAttentionFusion, self).__init__()
        
        self.cam_channels = cam_channels
        self.radar_channels = radar_channels
        
        # Project radar features to match camera channel dimension
        self.radar_proj = nn.Sequential(
            nn.Linear(radar_channels, cam_channels),
            nn.LayerNorm(cam_channels),
            nn.ReLU(inplace=True)
        )
        
        # Multi-head cross attention
        self.cross_attn = nn.MultiheadAttention(
            embed_dim=cam_channels,
            num_heads=num_heads,
            dropout=dropout,
            batch_first=True
        )
        
        # Post-attention feed-forward network
        self.ffn = nn.Sequential(
            nn.Linear(cam_channels, cam_channels * 2),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(cam_channels * 2, cam_channels)
        )
        
        # Layer norms for pre-norm transformer style
        self.norm1 = nn.LayerNorm(cam_channels)
        self.norm2 = nn.LayerNorm(cam_channels)
        
    def forward(self, cam_features, radar_features):
        """
        Args:
            cam_features:   (B, C_cam, H, W) — camera bottleneck features
            radar_features: (B, C_radar)      — encoded radar features (global vector)
        
        Returns:
            fused_features: (B, C_cam, H, W) — same shape as input camera features
        """
        B, C, H, W = cam_features.shape
        
        # Flatten spatial dims: (B, C, H, W) → (B, H*W, C)
        cam_flat = cam_features.permute(0, 2, 3, 1).reshape(B, H * W, C)
        
        # Project radar to camera channel dim: (B, C_radar) → (B, 1, C_cam)
        radar_proj = self.radar_proj(radar_features).unsqueeze(1)
        
        # Cross-attention: camera queries, radar keys/values
        # Q = cam_flat (B, H*W, C), K = V = radar_proj (B, 1, C)
        residual = cam_flat
        cam_normed = self.norm1(cam_flat)
        attn_out, _ = self.cross_attn(
            query=cam_normed,
            key=radar_proj,
            value=radar_proj
        )
        cam_flat = residual + attn_out
        
        # Feed-forward with residual
        residual = cam_flat
        cam_flat = residual + self.ffn(self.norm2(cam_flat))
        
        # Reshape back: (B, H*W, C) → (B, C, H, W)
        fused = cam_flat.reshape(B, H, W, C).permute(0, 3, 1, 2)
        
        return fused


class DoubleConv(nn.Module):
    """(convolution => [BN] => ReLU) * 2"""

    def __init__(self, in_channels, out_channels, mid_channels=None):
        super().__init__()
        if not mid_channels:
            mid_channels = out_channels
        self.double_conv = nn.Sequential(
            nn.Conv2d(in_channels, mid_channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(mid_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(mid_channels, out_channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )

    def forward(self, x):
        return self.double_conv(x)


class Down(nn.Module):
    """Downscaling with maxpool then double conv"""

    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.maxpool_conv = nn.Sequential(
            nn.MaxPool2d(2),
            DoubleConv(in_channels, out_channels)
        )

    def forward(self, x):
        return self.maxpool_conv(x)


class Up(nn.Module):
    """Upscaling then double conv"""

    def __init__(self, in_channels, out_channels, mid_channels, bilinear=True):
        super().__init__()

        self.up = nn.ConvTranspose2d(in_channels , mid_channels, kernel_size=2, stride=2)
        self.conv = DoubleConv(in_channels, out_channels)


    def forward(self, x1, x2):
        x1 = self.up(x1)
        # input is CHW
        diffY = x2.size()[2] - x1.size()[2]
        diffX = x2.size()[3] - x1.size()[3]

        x1 = F.pad(x1, [diffX // 2, diffX - diffX // 2,
                        diffY // 2, diffY - diffY // 2])
        # if you have padding issues, see
        # https://github.com/HaiyongJiang/U-Net-Pytorch-Unstructured-Buggy/commit/0e854509c2cea854e247a9c615f175f76fbb2e3a
        # https://github.com/xiaopeng-liao/Pytorch-UNet/commit/8ebac70e633bac59fc22bb5195e513d5832fb3bd
        x = torch.cat([x2, x1], dim=1)
        return self.conv(x)


class OutConv(nn.Module):
    def __init__(self, in_channels, out_channels):
        super(OutConv, self).__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size=1)

    def forward(self, x):
        return self.conv(x)

    
class RadarCamUNet(nn.Module):
    """
    U-Net with radar feature injection at the bottleneck.
    
    Supports two fusion modes:
      - 'concat':          Original torch.cat() fusion (legacy)
      - 'cross_attention':  Learned cross-attention fusion (recommended)
    """
    def __init__(self, in_channels, out_channels, mid_channels, radar_channels, fusion_type='cross_attention'):
        super(RadarCamUNet, self).__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.num_mid_channels = len(mid_channels)
        self.down_list = nn.ModuleList()
        self.up_list = nn.ModuleList()
        self.radar_channels = radar_channels
        self.fusion_type = fusion_type

        self.inc = DoubleConv(in_channels, mid_channels[0])
        for i in range(self.num_mid_channels-2):
            self.down_list.append(Down(mid_channels[i], mid_channels[i+1]))
        
        self.down_list.append(Down(mid_channels[-2], mid_channels[-1]))
        
        # Build the upsampling path based on fusion type
        if fusion_type == 'concat':
            # Legacy: concatenate radar channels, so first Up block has extra input channels
            self.up_list.append(Up(mid_channels[-1]+radar_channels, mid_channels[-2], mid_channels[-1]+radar_channels-mid_channels[-2]))
        elif fusion_type == 'cross_attention':
            # Cross-attention: output has same channels as camera bottleneck
            self.cross_attention = CrossAttentionFusion(
                cam_channels=mid_channels[-1],
                radar_channels=radar_channels,
                num_heads=min(4, mid_channels[-1]),  # Ensure heads divides channels
                dropout=0.1
            )
            self.up_list.append(Up(mid_channels[-1], mid_channels[-2], mid_channels[-1]-mid_channels[-2]))
        elif fusion_type == 'none':
            # Camera-only: no radar injection
            self.up_list.append(Up(mid_channels[-1], mid_channels[-2], mid_channels[-1]-mid_channels[-2]))
        else:
            raise ValueError(f"Unknown fusion_type: {fusion_type}. Use 'concat', 'cross_attention', or 'none'.")
        
        for i in range(self.num_mid_channels-2, 1, -1):
            self.up_list.append(Up(mid_channels[i], mid_channels[i-1], mid_channels[i]-mid_channels[i-1]))
        self.up_list.append(Up(mid_channels[1], mid_channels[0], mid_channels[1]-mid_channels[0]))
        
        self.outc = OutConv(mid_channels[0], out_channels)

    def required_radar_size(self, x_depth):
        x_enc = []
        x_enc.append(self.inc(x_depth))
        for i in range(len(self.down_list)):
            x_enc.append(self.down_list[i](x_enc[-1]))
        if self.fusion_type == 'concat':
            print("The required radar size is: (batch, " + str(self.radar_channels*x_enc[-1].shape[2]*x_enc[-1].shape[3]) + ")")
        else:
            print(f"Fusion type: {self.fusion_type} — radar size is: (batch, {self.radar_channels})")
            print(f"Bottleneck spatial size: {x_enc[-1].shape[2]} x {x_enc[-1].shape[3]}")

    def forward(self, x_depth, x_radar):
        
        x_enc = []
        x_enc.append(self.inc(x_depth))
        for i in range(len(self.down_list)):
            x_enc.append(self.down_list[i](x_enc[-1]))
        
        if self.fusion_type == 'concat':
            # Legacy concatenation fusion
            x_radar = x_radar.view(x_radar.shape[0], self.radar_channels, x_enc[-1].shape[2], x_enc[-1].shape[3])
            x_enc[-1] = torch.cat([x_enc[-1], x_radar], dim=1)
        elif self.fusion_type == 'cross_attention':
            # Cross-attention fusion: radar stays as global vector
            x_enc[-1] = self.cross_attention(x_enc[-1], x_radar)
        # For fusion_type == 'none', we do nothing to x_enc[-1]
         
        x = self.up_list[0](x_enc.pop(), x_enc.pop())
        
        for i in range(1, len(self.up_list)):
            x = self.up_list[i](x, x_enc.pop())
        x = self.outc(x)
        return x

    
class RadarCamModel(nn.Module):
    """
    Full Radar-Camera fusion model.
    
    Args:
        radar_channels_conv:   List of channels for RadarEncoder 1D convolutions
        unet_mid_channels:     List of channels for U-Net encoder/decoder
        unet_radar_channels:   Number of radar feature channels injected into U-Net
        radar_input_features:  Number of input features per radar point (3 or 6)
        fusion_type:           'concat' or 'cross_attention'
        use_radar:             If False, runs camera-only (for ablation baseline)
    """
    def __init__(self, radar_channels_conv, unet_mid_channels, unet_radar_channels,
                 radar_input_features=3, fusion_type='cross_attention', use_radar=True):
        super(RadarCamModel, self).__init__()
        self.use_radar = use_radar
        self.fusion_type = fusion_type
        
        if use_radar:
            self.radar_encoder = RadarEncoder(radar_channels_conv, in_features=radar_input_features)
            self.unet = RadarCamUNet(1, 1, unet_mid_channels, unet_radar_channels, fusion_type=fusion_type)
        else:
            # Camera-only mode: no radar encoder, no fusion
            self.radar_encoder = None
            self.unet = RadarCamUNet(1, 1, unet_mid_channels, unet_radar_channels, fusion_type='none')
            # Override: we'll skip radar entirely in forward()

    def required_radar_size(self, x_depth):
        self.unet.required_radar_size(x_depth)
        
    def forward(self, depthmap, radar=None):
        if self.use_radar and radar is not None:
            radar_enc = self.radar_encoder(radar)
            output = self.unet(depthmap, radar_enc)
        else:
            # Camera-only forward: create zero radar features
            x_enc = []
            x_enc.append(self.unet.inc(depthmap))
            for i in range(len(self.unet.down_list)):
                x_enc.append(self.unet.down_list[i](x_enc[-1]))
            
            # No radar fusion — go straight to decoder
            x = self.unet.up_list[0](x_enc.pop(), x_enc.pop())
            for i in range(1, len(self.unet.up_list)):
                x = self.unet.up_list[i](x, x_enc.pop())
            output = self.unet.outc(x)
            
        output = torch.sigmoid(output)
        return output

    
if __name__ == '__main__':
    
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}\n")
    
    # ==========================================
    # Test 1: Legacy concat fusion (3 features)
    # ==========================================
    print("=" * 50)
    print("Test 1: Concat fusion with 3 radar features (legacy)")
    print("=" * 50)
    
    radar_data = torch.randn(32, 3, 100).to(device)
    depth_data = torch.randn(32, 1, 450, 800).to(device)
    radar_channels_conv = [64, 128, 256, 432]
    unet_channels = [2, 4, 8, 12, 16, 24, 32, 48]
    
    model = RadarCamModel(
        radar_channels_conv, unet_channels, 24,
        radar_input_features=3,
        fusion_type='concat'
    ).to(device)
    model.required_radar_size(depth_data)
    output = model(depth_data, radar_data)
    
    n_params = sum([p.numel() for p in model.parameters()])
    print(f"Total params: {n_params:,}")
    print(f"Output shape: {output.shape}")
    print("✓ Concat fusion test passed\n")
    
    # ==========================================
    # Test 2: Cross-attention fusion (3 features)
    # ==========================================
    print("=" * 50)
    print("Test 2: Cross-attention fusion with 3 radar features")
    print("=" * 50)
    
    # For cross-attention, radar encoder output must match unet_radar_channels
    # The radar encoder final channel must equal unet_radar_channels
    radar_channels_conv_attn = [64, 128, 256, 24]  # Last = unet_radar_channels
    
    model_attn = RadarCamModel(
        radar_channels_conv_attn, unet_channels, 24,
        radar_input_features=3,
        fusion_type='cross_attention'
    ).to(device)
    model_attn.required_radar_size(depth_data)
    output_attn = model_attn(depth_data, radar_data)
    
    n_params_attn = sum([p.numel() for p in model_attn.parameters()])
    print(f"Total params: {n_params_attn:,}")
    print(f"Output shape: {output_attn.shape}")
    
    # Verify gradient flow
    loss = output_attn.mean()
    loss.backward()
    print("✓ Cross-attention fusion test passed (gradient flow OK)\n")
    
    # ==========================================
    # Test 3: Enhanced 6-feature radar
    # ==========================================
    print("=" * 50)
    print("Test 3: Cross-attention with 6 radar features (enhanced)")
    print("=" * 50)
    
    radar_data_6 = torch.randn(32, 6, 100).to(device)
    
    model_6f = RadarCamModel(
        radar_channels_conv_attn, unet_channels, 24,
        radar_input_features=6,
        fusion_type='cross_attention'
    ).to(device)
    output_6f = model_6f(depth_data, radar_data_6)
    
    n_params_6f = sum([p.numel() for p in model_6f.parameters()])
    print(f"Total params: {n_params_6f:,}")
    print(f"Output shape: {output_6f.shape}")
    print("✓ Enhanced 6-feature test passed\n")
    
    # ==========================================
    # Test 4: Camera-only baseline
    # ==========================================
    print("=" * 50)
    print("Test 4: Camera-only baseline (no radar)")
    print("=" * 50)
    
    model_cam_only = RadarCamModel(
        radar_channels_conv, unet_channels, 24,
        use_radar=False
    ).to(device)
    output_cam = model_cam_only(depth_data)
    
    n_params_cam = sum([p.numel() for p in model_cam_only.parameters()])
    print(f"Total params: {n_params_cam:,}")
    print(f"Output shape: {output_cam.shape}")
    print("✓ Camera-only baseline test passed\n")
    
    print("=" * 50)
    print("All model tests passed! ✓")
    print("=" * 50)