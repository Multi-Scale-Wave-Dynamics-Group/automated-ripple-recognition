#!/usr/bin/env python3
"""Add a self-contained clickable browser GUI to a blind patch-review package."""

from __future__ import annotations

import argparse
import csv
import html
import json
from pathlib import Path


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def build_gui(reviewer: str, rows: list[dict[str, str]]) -> str:
    cases = [
        {"blind_id": row["blind_id"], "image_path": row["image_path"]}
        for row in rows
    ]
    cases_json = json.dumps(cases, separators=(",", ":")).replace("</", "<\\/")
    reviewer_html = html.escape(reviewer)
    return fr"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Reviewer {reviewer_html} clickable blind patch review</title>
<style>
:root {{ color-scheme: light dark; --accent:#1570a6; --selected:#0b8f55; }}
* {{ box-sizing:border-box; }}
body {{ margin:0; font:15px/1.35 system-ui,sans-serif; background:#202124; color:#eee; }}
header {{ position:sticky; top:0; z-index:5; display:flex; flex-wrap:wrap; gap:.55rem;
  align-items:center; padding:.55rem .8rem; background:#111; border-bottom:1px solid #555; }}
button, select, input, textarea {{ font:inherit; }}
button {{ cursor:pointer; border:1px solid #777; border-radius:5px; padding:.48rem .68rem;
  background:#333; color:#fff; }}
button:hover {{ background:#444; }} button.selected {{ background:var(--selected); border-color:#8effc2; }}
button.primary {{ background:var(--accent); }} button.warn {{ background:#8d3d13; }}
.progress {{ min-width:190px; }} progress {{ width:150px; vertical-align:middle; }}
main {{ display:grid; grid-template-columns:minmax(330px,1.2fr) minmax(390px,1fr);
  min-height:calc(100vh - 55px); }}
.viewer {{ display:flex; flex-direction:column; align-items:center; justify-content:center;
  padding:1rem; background:#555; overflow:auto; }}
.viewer img {{ width:min(68vmin,680px); height:min(68vmin,680px); object-fit:contain;
  image-rendering:pixelated; background:#808080; border:2px solid #aaa; }}
.controls {{ padding:1rem 1.15rem 3rem; overflow:auto; background:#242424; }}
h1 {{ font-size:1.15rem; margin:.2rem 0; }} h2 {{ font-size:1rem; margin:1rem 0 .4rem; }}
.case-id {{ font:1rem ui-monospace,monospace; }}
.buttons {{ display:flex; flex-wrap:wrap; gap:.45rem; }}
.quick button {{ min-height:3.2rem; min-width:46%; font-weight:650; }}
.hint {{ color:#bbb; font-size:.88rem; }}
textarea {{ width:100%; min-height:65px; padding:.45rem; }}
select {{ padding:.4rem; max-width:100%; }}
.status {{ padding:.45rem .7rem; border-radius:4px; background:#333; }}
.status.saved {{ color:#9df5bc; }}
.footer-actions {{ margin-top:1.2rem; display:flex; flex-wrap:wrap; gap:.5rem; }}
label.inline {{ display:inline-flex; align-items:center; gap:.35rem; }}
kbd {{ border:1px solid #777; border-radius:3px; padding:.08rem .3rem; background:#333; }}
@media (max-width:850px) {{ main {{ grid-template-columns:1fr; }} .viewer {{ min-height:55vh; }}
  .viewer img {{ width:min(86vw,650px); height:min(86vw,650px); }} }}
</style>
</head>
<body>
<header>
  <button id="prev">← Previous</button>
  <button id="next">Next →</button>
  <button id="nextUnanswered" class="primary">Next unanswered</button>
  <span class="progress"><progress id="progress" max="{len(cases)}" value="0"></progress>
    <span id="progressText">0 / {len(cases)}</span></span>
  <label class="inline">Case <input id="jump" type="number" min="1" max="{len(cases)}" style="width:75px"></label>
  <span id="saveStatus" class="status saved">Saved locally</span>
</header>
<main>
  <section class="viewer">
    <h1><span id="position"></span> — <span id="blindId" class="case-id"></span></h1>
    <img id="patch" alt="Blinded 41 by 41 patch">
    <div class="buttons" style="margin-top:.7rem">
      <label class="inline">Contrast <input id="contrast" type="range" min="70" max="250" value="100"></label>
      <label class="inline"><input id="invert" type="checkbox"> Invert display</label>
    </div>
    <p class="hint">Display adjustments do not alter the exported decision or source image.</p>
  </section>
  <section class="controls">
    <h2>One-click morphology label</h2>
    <div class="buttons quick" id="quickLabels">
      <button data-label="clear_ripple_like"><kbd>1</kbd> Clear ripple-like</button>
      <button data-label="ambiguous"><kbd>2</kbd> Ambiguous</button>
      <button data-label="non_ripple_or_artifact"><kbd>3</kbd> Non-ripple / artifact</button>
      <button data-label="insufficient_information"><kbd>4</kbd> Insufficient information</button>
    </div>
    <p class="hint">A quick label fills editable defaults below. With auto-advance enabled,
      one click saves the case and moves forward.</p>
    <label class="inline"><input id="autoAdvance" type="checkbox" checked> Auto-advance after quick label</label>

    <h2>Confidence</h2><div class="buttons choice" id="confidence">
      <button data-value="high">High</button><button data-value="medium">Medium</button>
      <button data-value="low">Low</button></div>

    <h2>At least two parallel bands</h2><div class="buttons choice" id="bands">
      <button data-value="yes">Yes</button><button data-value="no">No</button>
      <button data-value="uncertain">Uncertain</button></div>

    <h2>Spatially coherent structure</h2><div class="buttons choice" id="coherence">
      <button data-value="yes">Yes</button><button data-value="no">No</button>
      <button data-value="uncertain">Uncertain</button></div>

    <h2>Artifact subtype</h2>
    <select id="artifact">
      <option value=""></option><option>not_applicable</option>
      <option>star_or_subtraction_residual</option><option>cloud_or_large_scale_front</option>
      <option>field_of_view_or_edge</option><option>instrumental</option>
      <option>unstructured_noise</option><option>other</option><option>uncertain</option>
    </select>

    <h2>Optional notes</h2>
    <label>Insufficient-information reason<br><input id="reason" style="width:100%"></label><br><br>
    <label>Comments<br><textarea id="comments"></textarea></label>

    <div class="footer-actions">
      <button id="export" class="primary">Export review CSV</button>
      <button id="importButton">Import prior CSV</button>
      <input id="importFile" type="file" accept=".csv,text/csv" hidden>
      <button id="clearCurrent" class="warn">Clear current case</button>
    </div>
    <p class="hint"><strong>Keyboard:</strong> <kbd>1</kbd>–<kbd>4</kbd> quick labels,
      <kbd>←</kbd>/<kbd>→</kbd> navigate, <kbd>U</kbd> next unanswered,
      <kbd>H</kbd>/<kbd>M</kbd>/<kbd>L</kbd> confidence, <kbd>E</kbd> export.
      Data are auto-saved in this browser, but export a CSV regularly as a backup.</p>
  </section>
</main>
<script>
"use strict";
const reviewer = {json.dumps(reviewer)};
const cases = {cases_json};
const fields = ["blind_id","reviewer_id","image_path","morphology_label","confidence",
  "at_least_two_parallel_bands","spatially_coherent_structure","artifact_subtype",
  "insufficient_information_reason","comments"];
const storageKey = "rrp-patch-review-v1-" + reviewer + "-{len(cases)}";
const blank = c => ({{blind_id:c.blind_id,reviewer_id:reviewer,image_path:c.image_path,
  morphology_label:"",confidence:"",at_least_two_parallel_bands:"",
  spatially_coherent_structure:"",artifact_subtype:"",
  insufficient_information_reason:"",comments:""}});
let records = Object.fromEntries(cases.map(c => [c.blind_id, blank(c)]));
let index = 0;
try {{ const saved=JSON.parse(localStorage.getItem(storageKey)); if(saved) Object.assign(records,saved); }} catch(e) {{}}
const $ = id => document.getElementById(id);
const current = () => records[cases[index].blind_id];
const presets = {{
  clear_ripple_like: {{confidence:"medium",at_least_two_parallel_bands:"yes",spatially_coherent_structure:"yes",artifact_subtype:"not_applicable"}},
  ambiguous: {{confidence:"low",at_least_two_parallel_bands:"uncertain",spatially_coherent_structure:"uncertain",artifact_subtype:"uncertain"}},
  non_ripple_or_artifact: {{confidence:"medium",at_least_two_parallel_bands:"no",spatially_coherent_structure:"no",artifact_subtype:"uncertain"}},
  insufficient_information: {{confidence:"low",at_least_two_parallel_bands:"uncertain",spatially_coherent_structure:"uncertain",artifact_subtype:"uncertain"}}
}};
function save() {{ localStorage.setItem(storageKey,JSON.stringify(records));
  $("saveStatus").textContent="Saved locally"; updateProgress(); }}
function selected(container,value,attr="value") {{
  document.querySelectorAll(`#${{container}} button`).forEach(b => b.classList.toggle("selected",b.dataset[attr]===value));
}}
function render() {{
  const c=cases[index], r=current();
  $("position").textContent=`Case ${{index+1}} of ${{cases.length}}`; $("blindId").textContent=c.blind_id;
  $("patch").src=c.image_path; $("jump").value=index+1;
  selected("quickLabels",r.morphology_label,"label"); selected("confidence",r.confidence);
  selected("bands",r.at_least_two_parallel_bands); selected("coherence",r.spatially_coherent_structure);
  $("artifact").value=r.artifact_subtype; $("reason").value=r.insufficient_information_reason;
  $("comments").value=r.comments; updateProgress();
}}
function updateProgress() {{ const done=Object.values(records).filter(r=>r.morphology_label).length;
  $("progress").value=done; $("progressText").textContent=`${{done}} / ${{cases.length}}`; }}
function go(delta) {{ index=(index+delta+cases.length)%cases.length; render(); }}
function nextUnanswered() {{ for(let step=1;step<=cases.length;step++) {{ const j=(index+step)%cases.length;
  if(!records[cases[j].blind_id].morphology_label) {{ index=j; render(); return; }} }} alert("All cases have a morphology label."); }}
function quick(label) {{ const r=current(); r.morphology_label=label; Object.assign(r,presets[label]); save(); render();
  if($("autoAdvance").checked) setTimeout(nextUnanswered,90); }}
document.querySelectorAll("#quickLabels button").forEach(b=>b.onclick=()=>quick(b.dataset.label));
for(const [container,field] of [["confidence","confidence"],["bands","at_least_two_parallel_bands"],["coherence","spatially_coherent_structure"]])
  document.querySelectorAll(`#${{container}} button`).forEach(b=>b.onclick=()=>{{current()[field]=b.dataset.value;save();render();}});
for(const [id,field] of [["artifact","artifact_subtype"],["reason","insufficient_information_reason"],["comments","comments"]])
  $(id).addEventListener("input",e=>{{current()[field]=e.target.value;save();}});
$("prev").onclick=()=>go(-1); $("next").onclick=()=>go(1); $("nextUnanswered").onclick=nextUnanswered;
$("jump").onchange=e=>{{const n=Math.max(1,Math.min(cases.length,Number(e.target.value)||1));index=n-1;render();}};
function displayFilter() {{ $("patch").style.filter=`contrast(${{$("contrast").value}}%) invert(${{$("invert").checked?1:0}})`; }}
$("contrast").oninput=displayFilter; $("invert").onchange=displayFilter;
function csvCell(v) {{ const s=String(v??""); return /[\",\n\r]/.test(s)?'"'+s.replaceAll('"','""')+'"':s; }}
function exportCsv() {{ const lines=[fields.join(",")]; for(const c of cases) lines.push(fields.map(f=>csvCell(records[c.blind_id][f])).join(","));
  const blob=new Blob([lines.join("\r\n")+"\r\n"],{{type:"text/csv;charset=utf-8"}}), a=document.createElement("a");
  a.href=URL.createObjectURL(blob); a.download=`reviewer_${{reviewer}}_patch_labels_completed.csv`;a.click();URL.revokeObjectURL(a.href); }}
$("export").onclick=exportCsv; $("importButton").onclick=()=>$("importFile").click();
function parseCsv(text) {{ const out=[];let row=[],cell="",quoted=false;
  for(let i=0;i<text.length;i++) {{const ch=text[i];if(quoted){{if(ch==='"'&&text[i+1]==='"'){{cell+='"';i++;}}else if(ch==='"')quoted=false;else cell+=ch;}}
    else if(ch==='"')quoted=true;else if(ch===','){{row.push(cell);cell="";}}else if(ch==='\n'){{row.push(cell.replace(/\r$/, ""));out.push(row);row=[];cell="";}}else cell+=ch;}}
  if(cell||row.length){{row.push(cell);out.push(row);}} return out; }}
$("importFile").onchange=async e=>{{const table=parseCsv(await e.target.files[0].text()), headers=table[0];let count=0;
  for(const values of table.slice(1)){{const obj=Object.fromEntries(headers.map((h,i)=>[h,values[i]??""]));if(records[obj.blind_id]){{for(const f of fields.slice(3))if(f in obj)records[obj.blind_id][f]=obj[f];count++;}}}}
  save();render();alert(`Imported ${{count}} recognized cases.`);e.target.value="";}};
$("clearCurrent").onclick=()=>{{if(confirm("Clear all labels for this case?")){{records[cases[index].blind_id]=blank(cases[index]);save();render();}}}};
document.addEventListener("keydown",e=>{{if(["INPUT","TEXTAREA","SELECT"].includes(e.target.tagName))return;
  if(e.key>="1"&&e.key<="4")quick(["clear_ripple_like","ambiguous","non_ripple_or_artifact","insufficient_information"][Number(e.key)-1]);
  else if(e.key==="ArrowLeft")go(-1);else if(e.key==="ArrowRight")go(1);else if(e.key.toLowerCase()==="u")nextUnanswered();
  else if(e.key.toLowerCase()==="e")exportCsv();else if("hml".includes(e.key.toLowerCase())){{current().confidence=({{h:"high",m:"medium",l:"low"}})[e.key.toLowerCase()];save();render();}}
}});
render(); displayFilter();
</script>
</body></html>
"""


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--public-review",
        type=Path,
        default=Path("reviewer1_response/patch_blind_review/public_review"),
    )
    args = parser.parse_args()
    public = args.public_review.resolve()
    if not public.is_dir():
        raise FileNotFoundError(public)
    generated = []
    for reviewer in ("A", "B"):
        form = public / f"reviewer_{reviewer}_patch_labels.csv"
        rows = read_csv(form)
        if not rows or any(row.get("reviewer_id") != reviewer for row in rows):
            raise ValueError(f"invalid reviewer form: {form}")
        if len({row["blind_id"] for row in rows}) != len(rows):
            raise ValueError(f"duplicate blind IDs: {form}")
        target = public / f"reviewer_{reviewer}_clickable_review.html"
        target.write_text(build_gui(reviewer, rows))
        generated.append({"reviewer": reviewer, "cases": len(rows), "path": str(target)})
    print(json.dumps({"status": "PASS", "generated": generated}, indent=2))


if __name__ == "__main__":
    main()
