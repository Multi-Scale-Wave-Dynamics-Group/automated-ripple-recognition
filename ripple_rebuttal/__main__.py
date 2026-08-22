"""Module entry point for master rebuttal workflows."""
from __future__ import annotations
import argparse
import os
from pathlib import Path
from .master import generate, inventory, lineage

COMMANDS=("inventory","validate-lineage","create-splits","run-ablation","build-events","match-events","make-candidate-review","ingest-candidate-reviews","run-patch-robustness","make-visibility-study","ingest-visibility-reviews","analyze-seasonal","audit-durations","analyze-training-curves","check-consistency","write-manuscript-results","write-reviewer1-response","complete")

def parser()->argparse.ArgumentParser:
    root=argparse.ArgumentParser(prog="python -m ripple_rebuttal");sub=root.add_subparsers(dest="command",required=True)
    for name in COMMANDS:
        item=sub.add_parser(name);item.add_argument("--config",default="configs/master_rebuttal.yaml");item.add_argument("--repo-root",default=os.environ.get("REPO_ROOT","."));item.add_argument("--previous-output-root",default=os.environ.get("PREVIOUS_OUTPUT_ROOT","outputs"));item.add_argument("--output-root",default=os.environ.get("OUTPUT_ROOT","outputs/master_rebuttal_20260721_v1"));item.add_argument("--dry-run",action="store_true");item.add_argument("--resume",action="store_true");item.add_argument("--only");item.add_argument("--skip-valid-existing-results",action="store_true")
    return root

def main(argv:list[str]|None=None)->int:
    args=parser().parse_args(argv);repo=Path(args.repo_root).resolve();output=Path(args.output_root)
    if not output.is_absolute():output=repo/output
    if args.dry_run:generate(repo,output,dry_run=True);return 0
    if args.command=="inventory":result=inventory(repo,output)
    elif args.command=="validate-lineage":result=lineage(repo,output)
    else:result=generate(repo,output)
    print(result);return 0 if result.get("status")!="INVALID" else 2

if __name__=="__main__":raise SystemExit(main())
