import torch
import torch.nn as nn
import torch.nn.functional as F
import math

# Advanced Attention Mechanisms
class CBAM(nn.Module):
    """Convolutional Block Attention Module"""
    def __init__(self, channels, reduction=16):
        super(CBAM, self).__init__()
        # Channel Attention
        self.channel_attention = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(channels, channels // reduction, 1),
            nn.ReLU(inplace=True),
            nn.Conv2d(channels // reduction, channels, 1),
            nn.Sigmoid()
        )
        
        # Spatial Attention
        self.spatial_attention = nn.Sequential(
            nn.Conv2d(2, 1, 7, padding=3),
            nn.Sigmoid()
        )
    
    def forward(self, x):
        # Channel attention
        ca = self.channel_attention(x)
        x = x * ca
        
        # Spatial attention
        avg_pool = torch.mean(x, dim=1, keepdim=True)
        max_pool = torch.max(x, dim=1, keepdim=True)[0]
        sa_input = torch.cat([avg_pool, max_pool], dim=1)
        sa = self.spatial_attention(sa_input)
        x = x * sa
        
        return x

# Multi-Scale Feature Extraction
class MultiScaleBlock(nn.Module):
    def __init__(self, in_channels, out_channels):
        super(MultiScaleBlock, self).__init__()
        branch_channels = out_channels // 4
        
        self.branch1 = nn.Sequential(
            nn.Conv2d(in_channels, branch_channels, 1),
            nn.BatchNorm2d(branch_channels),
            nn.GELU()
        )
        
        self.branch2 = nn.Sequential(
            nn.Conv2d(in_channels, branch_channels, 3, padding=1),
            nn.BatchNorm2d(branch_channels),
            nn.GELU()
        )
        
        self.branch3 = nn.Sequential(
            nn.Conv2d(in_channels, branch_channels, 5, padding=2),
            nn.BatchNorm2d(branch_channels),
            nn.GELU()
        )
        
        # Dilated convolution for larger receptive field
        self.branch4 = nn.Sequential(
            nn.Conv2d(in_channels, branch_channels, 3, padding=2, dilation=2),
            nn.BatchNorm2d(branch_channels),
            nn.GELU()
        )
        
        self.fusion = nn.Sequential(
            nn.Conv2d(out_channels, out_channels, 1),
            nn.BatchNorm2d(out_channels)
        )
    
    def forward(self, x):
        b1 = self.branch1(x)
        b2 = self.branch2(x)
        b3 = self.branch3(x)
        b4 = self.branch4(x)
        
        out = torch.cat([b1, b2, b3, b4], dim=1)
        out = self.fusion(out)
        return out

# Advanced Residual Block with CBAM
class AdvancedResBlock(nn.Module):
    def __init__(self, channels, use_cbam=True, drop_rate=0.1):
        super(AdvancedResBlock, self).__init__()
        self.conv1 = nn.Conv2d(channels, channels, 3, padding=1, groups=channels//4)  # Grouped conv
        self.bn1 = nn.GroupNorm(8, channels)  # GroupNorm instead of BatchNorm
        self.conv2 = nn.Conv2d(channels, channels, 3, padding=1, groups=channels//4)
        self.bn2 = nn.GroupNorm(8, channels)
        
        self.cbam = CBAM(channels) if use_cbam else nn.Identity()
        self.dropout = nn.Dropout2d(drop_rate) if drop_rate > 0 else nn.Identity()
        
        # Stochastic depth
        self.drop_path_rate = drop_rate
        
    def drop_path(self, x, drop_prob: float = 0.0, training: bool = False):
        if drop_prob == 0.0 or not training:
            return x
        keep_prob = 1 - drop_prob
        shape = (x.shape[0],) + (1,) * (x.ndim - 1)
        random_tensor = keep_prob + torch.rand(shape, dtype=x.dtype, device=x.device)
        random_tensor.floor_()
        output = x.div(keep_prob) * random_tensor
        return output
        
    def forward(self, x):
        identity = x
        
        out = F.gelu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        out = self.cbam(out)
        out = self.dropout(out)
        
        # Stochastic depth
        if self.training and self.drop_path_rate > 0:
            out = self.drop_path(out, self.drop_path_rate, self.training)
        
        return F.gelu(out + identity)

# Feature Pyramid Network Component
class FPNBlock(nn.Module):
    def __init__(self, in_channels_list, out_channels):
        super(FPNBlock, self).__init__()
        self.lateral_convs = nn.ModuleList([
            nn.Conv2d(in_ch, out_channels, 1) for in_ch in in_channels_list
        ])
        self.fpn_convs = nn.ModuleList([
            nn.Conv2d(out_channels, out_channels, 3, padding=1) 
            for _ in in_channels_list
        ])
    
    def forward(self, features):
        # features: list of feature maps from different levels
        laterals = [conv(feat) for conv, feat in zip(self.lateral_convs, features)]
        
        # Top-down pathway
        for i in range(len(laterals) - 2, -1, -1):
            laterals[i] = laterals[i] + F.interpolate(
                laterals[i + 1], size=laterals[i].shape[-2:], mode='bilinear'
            )
        
        # Apply 3x3 convs
        fpn_outs = [conv(lateral) for conv, lateral in zip(self.fpn_convs, laterals)]
        return fpn_outs

# Self-Attention for Global Context
class SelfAttention(nn.Module):
    def __init__(self, in_channels):
        super(SelfAttention, self).__init__()
        self.in_channels = in_channels
        self.query = nn.Conv2d(in_channels, in_channels // 8, 1)
        self.key = nn.Conv2d(in_channels, in_channels // 8, 1)
        self.value = nn.Conv2d(in_channels, in_channels, 1)
        self.gamma = nn.Parameter(torch.zeros(1))
        
    def forward(self, x):
        batch_size, C, H, W = x.size()
        
        # Generate query, key, value
        proj_query = self.query(x).view(batch_size, -1, W * H).permute(0, 2, 1)
        proj_key = self.key(x).view(batch_size, -1, W * H)
        proj_value = self.value(x).view(batch_size, -1, W * H)
        
        # Attention
        energy = torch.bmm(proj_query, proj_key)
        attention = F.softmax(energy, dim=-1)
        out = torch.bmm(proj_value, attention.permute(0, 2, 1))
        out = out.view(batch_size, C, H, W)
        
        return self.gamma * out + x

# Main Advanced Network
class AdvancedRippleNet(nn.Module):
    def __init__(self, num_classes, input_size=(64, 64)):
        super(AdvancedRippleNet, self).__init__()
        
        # Initial feature extraction with multi-scale
        self.stem = nn.Sequential(
            MultiScaleBlock(1, 32),
            nn.GELU(),
            AdvancedResBlock(32, use_cbam=True)
        )
        
        # Encoder with progressive feature extraction
        self.encoder1 = nn.Sequential(
            MultiScaleBlock(32, 64),
            AdvancedResBlock(64),
            AdvancedResBlock(64),
            nn.MaxPool2d(2)  # 32x32
        )
        
        self.encoder2 = nn.Sequential(
            MultiScaleBlock(64, 128),
            AdvancedResBlock(128),
            AdvancedResBlock(128),
            SelfAttention(128),  # Add self-attention
            nn.MaxPool2d(2)  # 16x16
        )
        
        self.encoder3 = nn.Sequential(
            MultiScaleBlock(128, 256),
            AdvancedResBlock(256),
            AdvancedResBlock(256),
            nn.MaxPool2d(2)  # 8x8
        )
        
        self.encoder4 = nn.Sequential(
            MultiScaleBlock(256, 512),
            AdvancedResBlock(512),
            SelfAttention(512),
            nn.AdaptiveAvgPool2d((4, 4))  # 4x4
        )
        
        # Feature Pyramid Network for multi-scale features
        self.fpn = FPNBlock([64, 128, 256, 512], 128)
        
        # Global feature aggregation
        self.global_pool = nn.AdaptiveAvgPool2d(1)
        
        # Advanced classifier with multiple pathways
        self.feature_dim = 512 + 128 * 4  # FPN features + main features
        
        self.classifier = nn.Sequential(
            nn.Dropout(0.3),
            nn.Linear(self.feature_dim, 256),
            nn.GELU(),
            nn.Dropout(0.2),
            nn.Linear(256, 128),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(128, num_classes)
        )
        
        # Initialize weights
        self._initialize_weights()
    
    def _initialize_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, (nn.BatchNorm2d, nn.GroupNorm)):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, 0, 0.01)
                nn.init.constant_(m.bias, 0)
    
    def forward(self, x):
        # Feature extraction
        x0 = self.stem(x)
        x1 = self.encoder1(x0)
        x2 = self.encoder2(x1)
        x3 = self.encoder3(x2)
        x4 = self.encoder4(x3)
        
        # FPN processing
        fpn_features = self.fpn([x1, x2, x3, x4])
        fpn_global = torch.cat([
            self.global_pool(feat).flatten(1) for feat in fpn_features
        ], dim=1)
        
        # Main path global pooling
        main_global = self.global_pool(x4).flatten(1)
        
        # Combine features
        combined_features = torch.cat([main_global, fpn_global], dim=1)
        
        # Classification
        output = self.classifier(combined_features)
        
        return output

# Lightweight version for comparison
class EfficientRippleNet(nn.Module):
    """Lighter version using depthwise separable convolutions"""
    def __init__(self, num_classes):
        super(EfficientRippleNet, self).__init__()
        
        def depthwise_separable_conv(in_ch, out_ch, stride=1):
            return nn.Sequential(
                # Depthwise
                nn.Conv2d(in_ch, in_ch, 3, stride=stride, padding=1, groups=in_ch),
                nn.BatchNorm2d(in_ch),
                nn.GELU(),
                # Pointwise
                nn.Conv2d(in_ch, out_ch, 1),
                nn.BatchNorm2d(out_ch),
                nn.GELU()
            )
        
        self.features = nn.Sequential(
            nn.Conv2d(1, 32, 3, padding=1),
            nn.BatchNorm2d(32),
            nn.GELU(),
            
            depthwise_separable_conv(32, 64),
            CBAM(64),
            nn.MaxPool2d(2),
            
            depthwise_separable_conv(64, 128),
            CBAM(128),
            nn.MaxPool2d(2),
            
            depthwise_separable_conv(128, 256),
            SelfAttention(256),
            nn.AdaptiveAvgPool2d(1)
        )
        
        self.classifier = nn.Sequential(
            nn.Dropout(0.2),
            nn.Linear(256, num_classes)
        )
    
    def forward(self, x):
        x = self.features(x)
        x = x.view(x.size(0), -1)
        return self.classifier(x)