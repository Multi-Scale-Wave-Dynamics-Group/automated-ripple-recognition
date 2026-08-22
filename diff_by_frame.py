import xarray as xr
import numpy as np
import os
import glob
import matplotlib.pyplot as plt
from matplotlib import cm

# ------------------------------
# Config
# ------------------------------
indir = "/glade/campaign/univ/uerf0005/scratch/RRP/ALOASI_imager/Original_NC/2010"
pattern = os.path.join(indir, "*.nc")
var = "intensity"
outdir = os.path.join(indir, "diff_nc_frame")   # save NetCDF results
imgdir = os.path.join(indir, "diff_images_frame")  # save grayscale images
os.makedirs(outdir, exist_ok=True)
os.makedirs(imgdir, exist_ok=True)
def img_norm(img):
    """Robust normalization using median and MAD."""
    a = np.median(img)
    b = np.median(np.abs(img - a))
    imgn = 0.5 * (img - a) / (b * 4.0) + 0.5
    return np.clip(imgn, 0, 1)
# ------------------------------
# Loop over all NetCDF files
# ------------------------------
for fname in sorted(glob.glob(pattern)):
    print(f"Processing: {os.path.basename(fname)}")
    
    try:
        ds = xr.open_dataset(fname, engine="netcdf4")
        
        # --- Check variable exists ---
        if var not in ds:
            print(f"⚠️  Variable '{var}' not found in {fname}, skipping.")
            ds.close()
            continue
        
        A = ds[var]
        
        # --- Skip if less than 2 time steps ---
        if A.sizes.get("time", 0) < 2:
            print(f"⚠️  Only one time frame in {fname}, skipping.")
            ds.close()
            continue
        
        # ------------------------------
        # Compute frame-to-frame differences
        # ------------------------------
        D = A.diff(dim="time")  # (time-1, lon, lat)
        
        # --- Assign new time coordinates ---
        if np.issubdtype(ds["time"].dtype, np.timedelta64) or np.issubdtype(ds["time"].dtype, np.number):
            new_time = 0.5 * (ds["time"].values[1:] + ds["time"].values[:-1])
        else:
            new_time = ds["time"].isel(time=slice(1, None))
        
        D = D.assign_coords(time=new_time)
        D.name = f"{var}_diff"
        D.attrs["description"] = f"Frame-to-frame difference of {var}"
        
        # ------------------------------
        # Save each time frame as NetCDF and grayscale image
        # ------------------------------
        base_name = os.path.basename(fname).replace(".nc", "")
        num_frames = D.sizes["time"]
        print(f"   Generating {num_frames} NetCDF files and grayscale images...")
        
        for t_idx in range(num_frames):
            # Extract single time frame
            frame_da = D.isel(time=t_idx)
            frame_data = frame_da.values
            
            # Handle NaN values
            if np.all(np.isnan(frame_data)):
                print(f"   ⚠️  Frame {t_idx} is all NaN, skipping.")
                continue
            
            # ------------------------------
            # Generate timestamp string from time coordinate
            # ------------------------------
            time_value = frame_da.time.values
            
            # Convert time to datetime
            try:
                if np.issubdtype(type(time_value), np.datetime64):
                    dt = np.datetime64(time_value, 'ns').astype('datetime64[s]').astype('O')
                else:
                    # If it's already a datetime object or other format
                    dt = time_value
                
                # Format as YYMMDDHHMMSSS (YY=year, MMDD=month/day, HHMMSSS=hour/min/sec)
                time_str = f"{dt.year % 100:02d}{dt.month:02d}{dt.day:02d}{dt.hour:02d}{dt.minute:02d}{dt.second:02d}"
            except:
                # Fallback to frame index if time parsing fails
                print(f"   ⚠️  Could not parse time for frame {t_idx}, using frame index instead.")
                time_str = f"frame{t_idx:04d}"
            
            # ------------------------------
            # Save as NetCDF file
            # ------------------------------
            nc_path = os.path.join(outdir, f"{time_str}_diff_{base_name}.nc")
            frame_da.to_netcdf(nc_path, mode="w", format="NETCDF4")
            
            # ------------------------------
            # Save as grayscale image
            # ------------------------------
            frame_normalized = img_norm(frame_data)
            # Convert to 0-255 range
            frame_uint8 = (frame_normalized * 255).astype(np.uint8)
            # Replace NaN with 0 (black)
            frame_uint8 = np.nan_to_num(frame_uint8, nan=0)
            
            # Save as grayscale image
            img_path = os.path.join(imgdir, f"{time_str}_diff_{base_name}.png")
            plt.imsave(img_path, frame_uint8, cmap='gray', vmin=0, vmax=255)
            
        print(f"✅ Saved {num_frames} NetCDF files and images")
        
        ds.close()
        
    except Exception as e:
        print(f"❌ Error processing {fname}: {e}")

print("\n✅ All NetCDF files processed successfully!")