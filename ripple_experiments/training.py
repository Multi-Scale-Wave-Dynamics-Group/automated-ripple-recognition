"""Strict controlled-model trainer for verified difference-patch manifests."""

from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path
import random
import time
from typing import Any

from ripple_rebuttal.ablation_train import _evaluate,_metrics
from ripple_rebuttal.utils import git_provenance,package_versions,seed_everything,write_csv,write_json

from .models import build_model

REQUIRED_FIELDS={"difference_patch_path","class_index","image_or_patch_id","observing_night_id","event_id","split","repeat_number","random_seed","mad_center","mad_spread","standard_center","standard_spread","input_representation"}


class VerifiedDifferenceDataset:
    def __init__(self,rows,normalization,standard_k,epsilon,augment,seed):
        self.rows=rows; self.normalization=normalization; self.standard_k=standard_k; self.epsilon=epsilon; self.augment=augment; self.seed=seed; self.epoch=0
    def __len__(self): return len(self.rows)
    def set_epoch(self,value): self.epoch=value
    def __getitem__(self,index):
        import numpy as np
        import torch
        from torchvision.transforms import InterpolationMode
        from torchvision.transforms.functional import rotate
        row=self.rows[index]; patch=np.load(row["difference_patch_path"]).astype(np.float32)
        if row["input_representation"]!="verified_signed_time_difference": raise ValueError("unverified patch representation")
        if self.normalization=="mad": center=float(row["mad_center"]); spread=float(row["mad_spread"]); denominator=8*spread+self.epsilon
        else: center=float(row["standard_center"]); spread=float(row["standard_spread"]); denominator=self.standard_k*spread+self.epsilon
        image=np.clip((patch-center)/denominator+.5,0,1); tensor=torch.from_numpy(image)[None]
        if self.augment:
            token=f"{self.seed}|{self.epoch}|{row['image_or_patch_id']}"; local=random.Random(int(hashlib.sha256(token.encode()).hexdigest()[:16],16)); angle=local.uniform(-10,10)
            tensor=rotate(tensor,angle,interpolation=InterpolationMode.BILINEAR)
            if local.random()<.5: tensor=torch.flip(tensor,(-1,))
            if local.random()<.5: tensor=torch.flip(tensor,(-2,))
        return tensor,int(row["class_index"]),index


def validate_verified_manifest(rows:list[dict[str,str]],standard_k:float|None)->None:
    if not rows: raise ValueError("empty split manifest")
    missing=REQUIRED_FIELDS-set(rows[0])
    if missing: raise ValueError(f"verified difference manifest missing fields: {sorted(missing)}")
    if any(row["input_representation"]!="verified_signed_time_difference" for row in rows): raise ValueError("manifest contains unverified input representations")
    if standard_k is None or standard_k<=0: raise ValueError("training-only selected standard_k must be frozen before model fitting")
    if any(not Path(row["difference_patch_path"]).is_file() for row in rows): raise FileNotFoundError("one or more difference patches are missing")


def train_run(*,rows:list[dict[str,str]],repeat:int,normalization:str,architecture:str,
              config:dict[str,Any],output:Path,device:str="auto") -> dict[str,Any]:
    import torch
    from torch.utils.data import DataLoader
    subset=[row for row in rows if int(row["repeat_number"])==repeat]; standard_k=config["normalization"].get("standard_k")
    validate_verified_manifest(subset,float(standard_k) if standard_k is not None else None)
    seed=int(subset[0]["random_seed"]); seed_everything(seed,deterministic=True)
    if device=="auto": device="cuda" if torch.cuda.is_available() else "cpu"
    if device=="cuda" and not torch.cuda.is_available(): raise RuntimeError("CUDA requested but unavailable")
    epsilon=float(config["normalization"]["epsilon"]); data={}
    for split in ("train","validation","test"):
        selected=[row for row in subset if row["split"]==split]; data[split]=VerifiedDifferenceDataset(selected,normalization,float(standard_k),epsilon,split=="train",seed)
    batch=int(config["training"]["batch_size"]); generator=torch.Generator().manual_seed(seed)
    loaders={name:DataLoader(dataset,batch_size=batch,shuffle=name=="train",generator=generator if name=="train" else None,num_workers=0) for name,dataset in data.items()}
    model=build_model(use_se=architecture=="se_cnn",num_classes=int(config["architecture"]["classes"]),reduction=int(config["architecture"]["se_reduction"])).to(device)
    criterion=torch.nn.CrossEntropyLoss(); training=config["training"]
    optimizer=torch.optim.Adam(model.parameters(),lr=float(training["learning_rate"]),weight_decay=float(training["weight_decay"])); scheduler=torch.optim.lr_scheduler.StepLR(optimizer,int(training["step_size"]),float(training["gamma"]))
    run_dir=output/f"repeat_{repeat+1:02d}/{normalization}_{architecture}_seed{seed}"; run_dir.mkdir(parents=True,exist_ok=True); checkpoint=run_dir/"checkpoint.pt"
    best=float("inf"); stale=0; history=[]; started=time.perf_counter()
    for epoch in range(int(training["epochs"])):
        data["train"].set_epoch(epoch); model.train(); total=0.; labels=[]; scores=[]; count=0
        for inputs,targets,_ in loaders["train"]:
            inputs,targets=inputs.to(device),targets.to(device); optimizer.zero_grad(set_to_none=True); logits=model(inputs); loss=criterion(logits,targets); loss.backward(); optimizer.step()
            total+=float(loss)*len(targets); count+=len(targets); labels.extend(targets.cpu().tolist()); scores.extend(torch.softmax(logits.detach(),1)[:,1].cpu().tolist())
        validation_loss,vl,vs,_,_= _evaluate(model,loaders["validation"],device,criterion); vm=_metrics(vl,vs); history.append({"epoch":epoch+1,"train_loss":total/count,"validation_loss":validation_loss,"validation_pr_auc":vm["pr_auc"],"validation_f1":vm["f1"]})
        if validation_loss<best:
            best=validation_loss; stale=0; torch.save({"model_state":model.state_dict(),"repeat":repeat,"seed":seed,"normalization":normalization,"architecture":architecture,"config":config},checkpoint)
        else: stale+=1
        scheduler.step()
        if stale>=int(training["early_stopping_patience"]): break
    training_time=time.perf_counter()-started; model.load_state_dict(torch.load(checkpoint,map_location=device,weights_only=False)["model_state"])
    metrics={}; predictions=[]; inference=0.
    for split in ("validation","test"):
        loss,labels,scores,indices,elapsed=_evaluate(model,loaders[split],device,criterion); inference+=elapsed; metrics[split]={"loss":loss,**_metrics(labels,scores)}
        split_rows=data[split].rows
        for label,score,index in zip(labels,scores,indices): predictions.append({"split":split,"image_or_patch_id":split_rows[index]["image_or_patch_id"],"observing_night_id":split_rows[index]["observing_night_id"],"event_id":split_rows[index]["event_id"],"label":label,"model_score":score})
    result={"status":"COMPLETED","split_repeat":repeat+1,"random_seed":seed,"normalization":normalization,"architecture":architecture,"metrics":metrics,"training_time":training_time,"inference_time":inference,"parameter_count":sum(p.numel() for p in model.parameters() if p.requires_grad),"checkpoint_path":str(checkpoint.resolve()),"standard_k":float(standard_k),"versions":package_versions(),**git_provenance()}
    write_csv(run_dir/"epoch_metrics.csv",history); write_csv(run_dir/"score_predictions.csv",predictions); write_json(run_dir/"metrics.json",result); write_json(run_dir/"status.json",result); return result


def run_all(config:dict[str,Any],manifest:Path,output:Path,device="auto") -> list[dict[str,Any]]:
    rows=list(csv.DictReader(manifest.open())); results=[]
    for repeat in range(int(config["splits"]["repeats"])):
        for normalization in ("standard","mad"):
            for architecture in ("baseline","se_cnn"): results.append(train_run(rows=rows,repeat=repeat,normalization=normalization,architecture=architecture,config=config,output=output,device=device))
    return results
