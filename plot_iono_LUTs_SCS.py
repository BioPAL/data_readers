# -*- coding: utf-8 -*-
"""
Copyright 2025, European Space Agency (ESA)
Licensed under ESA Software Community Licence Permissive (Type 3) - v2.4
"""

import BiomassProduct
import sys
import os
import numpy as np
import matplotlib.pyplot as plt
import rasterio
from matplotlib.colors import Normalize

from scipy.interpolate import RegularGridInterpolator
from rasterio.control import GroundControlPoint
from rasterio.crs import CRS

def interpolate_geometry_to_slc(scs):
    """
    Interpolate geographic coordinates from the RGC grid
    to the SLC grid using the azimuth and slant range time axes.
    """

    # RGC coordinate axes
    az_rgc = scs.relativeAzimuthTimeRGC.values.astype("float64")
    rg_rgc = scs.slantRangeTimeRGC.values.astype("float64")

    # SLC coordinate axes
    az_slc = scs.relativeAzimuthTimeSLC.values.astype("float64")
    rg_slc = scs.slantRangeTimeSLC.values.astype("float64")

    # Geographic coordinates on RGC grid
    lat = scs.geometry_latitude.values.astype("float64")
    lon = scs.geometry_longitude.values.astype("float64")

    # Mask invalid geographic coordinates
    valid = (
        np.isfinite(lat) &
        np.isfinite(lon) &
        (np.abs(lat) <= 90) &
        (np.abs(lon) <= 180)
    )

    lat = np.where(valid, lat, np.nan)
    lon = np.where(valid, lon, np.nan)

    expected_shape = (az_rgc.size, rg_rgc.size)

    if lat.shape != expected_shape or lon.shape != expected_shape:
        raise ValueError("Geometry LUT dimensions do not match RGC axes.")

    # Handle longitude discontinuity near the antimeridian
    valid_lon = lon[np.isfinite(lon)]

    if valid_lon.size == 0:
        raise ValueError("No valid geographic coordinates.")

    lon_ref = valid_lon[0]
    lon = lon_ref + (lon - lon_ref + 180) % 360 - 180

    # Create interpolators
    interp_lat = RegularGridInterpolator(
        (az_rgc, rg_rgc),
        lat,
        method="linear",
        bounds_error=False,
        fill_value=np.nan
    )

    interp_lon = RegularGridInterpolator(
        (az_rgc, rg_rgc),
        lon,
        method="linear",
        bounds_error=False,
        fill_value=np.nan
    )

    # Create target SLC grid
    az_grid, rg_grid = np.meshgrid(
        az_slc,
        rg_slc,
        indexing="ij"
    )

    points = np.column_stack((
        az_grid.ravel(),
        rg_grid.ravel()
    ))

    # Interpolate geographic coordinates
    lat_slc = interp_lat(points).reshape(az_grid.shape)
    lon_slc = interp_lon(points).reshape(az_grid.shape)

    # Restore longitude convention [-180, 180]
    lon_slc = (lon_slc + 180) % 360 - 180

    print(f"[INFO] RGC geometry shape: {lat.shape}")
    print(f"[INFO] SLC geometry shape: {lat_slc.shape}")

    return lat_slc, lon_slc

    

def export_ionosphere_geotiff(scs, output_dir, nodata_value=-9999):
    """
    Export ionospheric LUTs as GeoTIFFs with geographic GCPs.

    Geographic coordinates are interpolated from the RGC grid
    to the SLC grid.

    Original LUT values and SAR geometry are preserved.
    No clipping or flipping is applied.
    """

    os.makedirs(output_dir, exist_ok=True)

    # Interpolate geographic coordinates to the SLC grid
    lat, lon = interpolate_geometry_to_slc(scs)

    valid_geo = np.isfinite(lat) & np.isfinite(lon)

    print(f"[DEBUG] Valid coordinates: {valid_geo.sum()}")

    gcps = []
    gcp_step = 10

    rows = sorted(set(list(range(0, lat.shape[0], gcp_step))+ [lat.shape[0] - 1]))
    cols = sorted(set( list(range(0, lat.shape[1], gcp_step))+ [lat.shape[1] - 1]))

    print(f"[DEBUG] Selected rows: {len(rows)}")
    print(f"[DEBUG] Selected cols: {len(cols)}")

    for row in rows:
        for col in cols:
            if not valid_geo[row, col]:
                continue

            gcps.append(
                GroundControlPoint(
                    row=float(row) + 0.5,
                    col=float(col) + 0.5,
                    x=float(lon[row, col]),
                    y=float(lat[row, col]),
                    z=0.0,
                    id=str(len(gcps)),
                    info=""
                )
            )

    print(f"[DEBUG] Created GCPs: {len(gcps)}")

    if len(gcps) < 4:
        print("[ERROR] Insufficient valid GCPs.")
        return

    gcp_crs = CRS.from_epsg(4326)

    print(f"[INFO] Number of GCPs: {len(gcps)}")

    # Identify ionospheric LUTs
    iono_vars = [
        attr for attr in scs.__dict__
        if attr.startswith("ionosphereCorrection_")]

    if not iono_vars:
        print("[WARNING] No ionospheric correction variables found.")
        return

    for var_name in iono_vars:

        lut = getattr(scs, var_name)
        data = lut.values.astype("float32")
        units = lut.attrs.get("units", "")

        name = var_name.replace("ionosphereCorrection_", "")
        out_path = os.path.join(output_dir, f"{name}.tif")

        # Check dimensions
        if data.shape != lat.shape:
            print(
                f"[WARNING] Shape mismatch for {name}: "
                f"{data.shape} != {lat.shape}, skipping."
            )
            continue

        # Read NoData value from NetCDF metadata
        fill_value = lut.encoding.get( "_FillValue", lut.attrs.get( "_FillValue",getattr(scs, "global_noDataValueFloat", nodata_value)))

        valid_mask = np.isfinite(data)

        if fill_value is not None:
            valid_mask &= data != fill_value

        valid_data = data[valid_mask]

        if valid_data.size == 0:
            print(f"[WARNING] No valid data for {name}, skipping.")
            continue

        # Preserve original scientific values
        data_filled = np.where(
            valid_mask,
            data,
            nodata_value
        ).astype("float32")

        # Export GeoTIFF with GCPs
        with rasterio.open( out_path,"w",driver="GTiff",height=data.shape[0], width=data.shape[1], count=1, dtype="float32",  nodata=nodata_value, compress="DEFLATE", gcps=gcps,  crs=gcp_crs ) as dst:
            dst.write(data_filled, 1)
            dst.set_band_description(1, name)
            if units:
                dst.set_band_unit(1, units)
            dst.update_tags(
                processorVersion=str( getattr(scs, "processorVersion", "Unknown")),
                formatVersion=str( getattr(scs, "global_formatVersion", "Unknown") ) )

        print(f"[INFO] GeoTIFF saved: {out_path}")

def export_ionosphere_png(scs, output_dir, nodata_value=-9999):
    """
    Export each ionosphereCorrection variable as a compact PNG image with colorbar.
    The color scale is based on mean ± 2*std. NaNs are shown as white.

    Parameters:
    - scs: BiomassProductSCS instance.
    - output_dir: folder where PNGs will be saved.
    - nodata_value: value to be masked (usually -9999).
    """


    os.makedirs(output_dir, exist_ok=True)

    iono_vars = [attr for attr in scs.__dict__ if attr.startswith("ionosphereCorrection_")]
    if not iono_vars:
        print("[WARNING] No ionospheric correction variables found.")
        return

    for var_name in iono_vars:
        lut = getattr(scs, var_name)
        data = lut.values.astype("float32")
        units = lut.attrs.get("units", "")

        name = var_name.replace("ionosphereCorrection_", "")
        out_path = os.path.join(output_dir, f"{name}.png")

        # Mask noData

        fill_value = lut.encoding.get(
            "_FillValue",
            lut.attrs.get(
                "_FillValue",
                getattr(scs, "global_noDataValueFloat", nodata_value)
            )
        )

        valid_mask = np.isfinite(data)

        if fill_value is not None:
            valid_mask &= data != fill_value

        data_masked = np.where(valid_mask, data, np.nan)
        valid_data = data_masked[valid_mask]

        if valid_data.size == 0:
            print(f"[WARNING] No valid data for {name}, skipping.")
            continue
        # Print LUT statistics
        valid_percentage = 100.0 * valid_data.size / data.size

        print(f"[INFO] {name} [{units}]")
        print(f"       Shape: {data.shape}")
        print(f"       Valid samples: {valid_percentage:.2f}%")
        print(f"       Min:  {np.min(valid_data):.6f}")
        print(f"       Max:  {np.max(valid_data):.6f}")
        print(f"       Mean: {np.mean(valid_data):.6f}")
        print(f"       Std:  {np.std(valid_data):.6f}")
        # Color scale based on mean ± 2 std
        mean = np.nanmean(valid_data)
        std = np.nanstd(valid_data)

        vmin = mean - 2 * std
        vmax = mean + 2 * std

        # Handle constant LUTs
        if vmin == vmax:
            delta = max(abs(float(mean)) * 1e-6, 1e-6)
            vmin = mean - delta
            vmax = mean + delta

        norm = Normalize(vmin=vmin, vmax=vmax)

        # Set up color map with white for NaNs
        cmap = plt.get_cmap("viridis").copy()
        cmap.set_bad(color='white')

        # Set figure size based on aspect ratio
        height, width = data_masked.shape
        fig_width = 5
        fig_height = fig_width * (height / width)

        fig, ax = plt.subplots(figsize=(fig_width, fig_height))
        im = ax.imshow(data_masked, cmap=cmap, norm=norm)
        ax.axis("off")

        # Colorbar
        cbar = plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        label = f"{name} [{units}]" if units else name
        cbar.set_label(label, fontsize=10)

        # Save image tightly
        fig.savefig(out_path, dpi=300, bbox_inches='tight', pad_inches=0)
        plt.close(fig)

        print(f"[INFO] PNG saved: {out_path}")


def main(input_folder, type_format):
    if not os.path.isdir(input_folder):
        print(f"[ERROR] Input folder does not exist: {input_folder}")
        sys.exit(1)
    
    
    scs = BiomassProduct.BiomassProductSCS(input_folder)
    print( f"[INFO] Processor version: "f"{getattr(scs, 'processorVersion', 'Unknown')}")
    print(f"[INFO] LUT format version: "f"{getattr(scs, 'global_formatVersion', 'Not available')}")

    output_dir = os.path.join(input_folder, "ionosphere_export")
    os.makedirs(output_dir, exist_ok=True)
    
    if not os.path.isdir(output_dir):
        print(f"[ERROR] Input folder does not exist: {input_folder}")
        sys.exit(1)

    if type_format == 'GEOTIFF':
        export_ionosphere_geotiff(scs, output_dir)
    
    elif type_format == 'PNG':
        export_ionosphere_png(scs, output_dir)

def print_help():
    print("Usage:")
    print("  python plot_iono_LUTs_SCS.py <input_folder> <output_format>")
    print("Arguments:")
    print("  <input_folder>   Path to the SCS product folder.")
    print("  <output_format>  Format to export: 'PNG' or  'GEOTIFF'")

if __name__ == "__main__":
    print('-----------------------------------')
    if len(sys.argv) < 3:
        print_help()
        sys.exit(1)

    input_folder = sys.argv[1]
    type_format = sys.argv[2].upper()

    if type_format not in ["PNG", "GEOTIFF"]:
        print(f"[ERROR] Unsupported format: {type_format}")
        print_help()
        sys.exit(1)
        
    main(input_folder, type_format)    
        
        
        