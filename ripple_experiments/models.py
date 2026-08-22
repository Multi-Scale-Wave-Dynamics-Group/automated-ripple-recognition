"""One common CNN backbone with SE as the only architectural toggle."""

from __future__ import annotations

from pathlib import Path
from typing import Any


def build_model(*, use_se: bool, num_classes: int = 2, reduction: int = 16):
    import torch
    from torch import nn

    class SEBlock(nn.Module):
        def __init__(self, channels: int):
            super().__init__(); hidden=max(1,channels//reduction)
            self.pool=nn.AdaptiveAvgPool2d(1)
            self.fc1=nn.Linear(channels,hidden); self.relu=nn.ReLU(inplace=True)
            self.fc2=nn.Linear(hidden,channels); self.gate=nn.Sigmoid()
        def forward(self,x):
            weights=self.pool(x).flatten(1); weights=self.gate(self.fc2(self.relu(self.fc1(weights))))
            return x*weights[:,:,None,None]

    class ConvStage(nn.Module):
        def __init__(self,index: int,in_channels: int,out_channels: int,pool: bool):
            super().__init__(); self.index=index
            self.conv=nn.Conv2d(in_channels,out_channels,kernel_size=3,stride=1,padding=1)
            self.bn=nn.BatchNorm2d(out_channels); self.relu=nn.ReLU(inplace=True)
            self.se=SEBlock(out_channels) if use_se else nn.Identity()
            self.pool=nn.MaxPool2d(2,2) if pool else nn.Identity()
        def forward(self,x): return self.pool(self.se(self.relu(self.bn(self.conv(x)))))

    class ControlledRippleCNN(nn.Module):
        def __init__(self):
            super().__init__(); channels=(16,32,32,64,64,128); incoming=1; stages=[]
            for index,outgoing in enumerate(channels,1):
                stages.append(ConvStage(index,incoming,outgoing,pool=index in {2,4,6})); incoming=outgoing
            self.features=nn.Sequential(*stages); self.global_pool=nn.AdaptiveAvgPool2d(1); self.classifier=nn.Linear(128,num_classes)
            self.use_se=use_se; self.reduction=reduction
        def forward(self,x): return self.classifier(self.global_pool(self.features(x)).flatten(1))

    return ControlledRippleCNN()


def non_se_signature(model) -> list[tuple[str,str,tuple[Any,...]]]:
    """Return configuration of every parameterized non-SE module."""
    from torch import nn
    rows=[]
    for name,module in model.named_modules():
        if ".se" in name or name.endswith("se"): continue
        if isinstance(module,nn.Conv2d): rows.append((name,"Conv2d",(module.in_channels,module.out_channels,module.kernel_size,module.stride,module.padding,module.bias is not None)))
        elif isinstance(module,nn.BatchNorm2d): rows.append((name,"BatchNorm2d",(module.num_features,module.eps,module.momentum,module.affine)))
        elif isinstance(module,nn.MaxPool2d): rows.append((name,"MaxPool2d",(module.kernel_size,module.stride,module.padding)))
        elif isinstance(module,nn.AdaptiveAvgPool2d): rows.append((name,"AdaptiveAvgPool2d",(module.output_size,)))
        elif isinstance(module,nn.Linear): rows.append((name,"Linear",(module.in_features,module.out_features,module.bias is not None)))
    return rows


def architecture_rows(model, input_shape: tuple[int,int,int,int]=(1,1,41,41)) -> list[dict[str,Any]]:
    """Trace leaf-module shapes and parameters for a manuscript table."""
    import torch
    hooks=[]; rows=[]
    def capture(name,module):
        def hook(_,inputs,output):
            rows.append({"layer_name":name,"operation":type(module).__name__,"input_dimensions":str(tuple(inputs[0].shape)),"output_dimensions":str(tuple(output.shape)),"parameter_count":sum(p.numel() for p in module.parameters(recurse=False)),"se_block_present":".se" in name,"reduction_ratio":getattr(model,"reduction","") if ".se" in name else ""})
        return hook
    for name,module in model.named_modules():
        if name and not any(module.children()): hooks.append(module.register_forward_hook(capture(name,module)))
    model.eval()
    with torch.inference_mode(): model(torch.zeros(input_shape))
    for hook in hooks: hook.remove()
    return rows


def write_architecture_outputs(output_root: Path) -> None:
    from ripple_rebuttal.utils import write_csv
    output_root.mkdir(parents=True,exist_ok=True)
    baseline,secnn=build_model(use_se=False),build_model(use_se=True)
    if non_se_signature(baseline)!=non_se_signature(secnn): raise AssertionError("non-SE architecture differs")
    for name,model in (("baseline_cnn",baseline),("se_cnn",secnn)):
        rows=architecture_rows(model); parameters=sum(p.numel() for p in model.parameters() if p.requires_grad)
        text=[f"{name}: {parameters} trainable parameters",""]+[f"{row['layer_name']}: {row['operation']} {row['input_dimensions']} -> {row['output_dimensions']} ({row['parameter_count']} parameters)" for row in rows]
        (output_root/f"{name}.txt").write_text("\n".join(text)+"\n")
    left={row["layer_name"]:row for row in architecture_rows(baseline)}; right={row["layer_name"]:row for row in architecture_rows(secnn)}
    comparison=[]
    for name in sorted(set(left)|set(right)):
        row=right.get(name) or left.get(name); comparison.append({**row,"baseline_present":name in left,"se_cnn_present":name in right})
    write_csv(output_root/"architecture_comparison.csv",comparison)
