import xarray as xr
import numpy as np
import os
import glob

# ------------------------------
# Config
# ------------------------------
indir = "/glade/campaign/univ/uerf0005/scratch/RRP/ALOASI_data/Original_NC/2010"
pattern = os.path.join(indir, "*.nc")
var = "intensity"
outdir = os.path.join(indir, "diff_nc")   # save results in a new subfolder
os.makedirs(outdir, exist_ok=True)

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
        # Save as new NetCDF file
        # ------------------------------
        out_path = os.path.join(outdir, os.path.basename(fname).replace(".nc", "_diff.nc"))
        D.to_netcdf(out_path, mode="w", format="NETCDF4")

        print(f"✅ Saved: {out_path}")

        ds.close()

    except Exception as e:
        print(f"❌ Error processing {fname}: {e}")

print("\n✅ All NetCDF files processed successfully!")
