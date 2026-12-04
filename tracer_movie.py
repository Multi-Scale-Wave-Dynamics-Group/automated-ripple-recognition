#!/usr/bin/env python3
"""
Create a time-evolving tracer movie from ripple tracer trajectories.
Each frame shows:
 - Classified image (grayscale)
 - Cyan tracer point(s)
 - Cyan trajectory line connecting previous frames
"""

import os
import pickle
import numpy as np
import matplotlib.pyplot as plt
import cv2

# --------------------------
# Config
# --------------------------
year = "2003"
outdir = "classified_plots"
traj_file = f"tracer_traj_{year}.pkl"
mov_name = f"tracer_movie_{year}.mp4"
fps = 5  # frames per second

# --------------------------
# Load trajectory data
# --------------------------
with open(traj_file, "rb") as f:
    traj_data = pickle.load(f)

fnList = traj_data.get("fnList", [])
tracer_traj = traj_data.get("tracer_traj", [])

if len(fnList) == 0:
    raise ValueError("❌ fnList is empty. Check your tracer_traj_2003.pkl.")
if len(tracer_traj) == 0:
    raise ValueError("❌ tracer_traj is empty. Check your tracer_traj_2003.pkl.")
if len(fnList) != len(tracer_traj):
    raise ValueError(f"❌ Mismatch: fnList={len(fnList)}, tracer_traj={len(tracer_traj)}")

# Safe sort
paired = sorted(zip(fnList, tracer_traj))
fnList, tracer_traj = zip(*paired)

# --------------------------
# Prepare video writer
# --------------------------
first_img_path = os.path.join(
    outdir, os.path.basename(fnList[0]).replace(".nc", ".png")
)
first_img = plt.imread(first_img_path)

h, w = first_img.shape[:2]
fourcc = cv2.VideoWriter_fourcc(*'MJPG')
video = cv2.VideoWriter(mov_name, fourcc, fps, (w, h))

# --------------------------
# Initialize trajectory storage
# --------------------------
plt.ioff()
all_points = []  # list of (x, y) points

# --------------------------
# Main plotting loop
# --------------------------
for i, (fname, pts) in enumerate(zip(fnList, tracer_traj)):

    img_path = os.path.join(outdir, os.path.basename(fname).replace(".nc", ".png"))
    if not os.path.exists(img_path):
        print(f"⚠️ Missing image for {fname}, skipping.")
        continue

    img = plt.imread(img_path)

    fig, ax = plt.subplots(figsize=(8, 6))
    ax.imshow(img, origin="upper")

    # -------------------------------------------------------
    # FIXED: p = (row, col) = (y, x), so we must SWAP
    # -------------------------------------------------------
    if len(pts) > 0:
        # correct coordinate ordering for matplotlib (x,y)
        py = np.mean([p[0] for p in pts])  # row  = y
        px = np.mean([p[1] for p in pts])  # col  = x
        all_points.append((px, py))
    else:
        if len(all_points) > 0:
            all_points.append(all_points[-1])

    # Draw trajectory line
    if len(all_points) > 1:
        px_hist = [p[0] for p in all_points]
        py_hist = [p[1] for p in all_points]
        ax.plot(px_hist, py_hist, "c-", linewidth=1.4, alpha=0.85)

    # Draw current tracer point
    if len(all_points) > 0:
        ax.plot(all_points[-1][0], all_points[-1][1], "c*", markersize=8)

    ax.set_title(f"Tracer Evolution — Frame {i+1}/{len(fnList)}", fontsize=10)
    ax.axis("off")

    # Render figure → numpy array
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    frame = np.asarray(renderer.buffer_rgba())[:, :, :3]
    frame = np.ascontiguousarray(frame, dtype=np.uint8)
    frame = cv2.resize(frame, (w, h))
    frame = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)

    video.write(frame)
    plt.close(fig)

video.release()
print(f"✅ Saved movie: {mov_name}")
