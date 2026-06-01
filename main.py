import math
import os
import tempfile
from typing import Any, Dict, List

import numpy as np
import requests
import rasterio
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from rasterio.io import MemoryFile
from rasterio.mask import mask as raster_mask
from rasterio.transform import xy
from shapely.geometry import mapping, shape
from shapely.geometry.base import BaseGeometry


app = FastAPI(
    title="GeoDEM Interpolation API",
    description="Backend API untuk GeoDEM Interpolation Lab",
    version="0.2.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


OPEN_TOPO_URL = "https://portal.opentopography.org/API/globaldem"

SUPPORTED_DEM_TYPES = {
    "SRTMGL3": "SRTM GL3 90m",
    "SRTMGL1": "SRTM GL1 30m",
    "SRTMGL1_E": "SRTM GL1 Ellipsoidal 30m",
    "AW3D30": "ALOS World 3D 30m",
    "AW3D30_E": "ALOS World 3D Ellipsoidal 30m",
    "NASADEM": "NASADEM Global DEM",
    "COP30": "Copernicus Global DSM 30m",
    "COP90": "Copernicus Global DSM 90m",
}

MAX_AOI_KM2 = float(os.getenv("MAX_AOI_KM2", "50"))


class DEMRequest(BaseModel):
    dem_type: str = Field(default="SRTMGL1")
    aoi_geojson: Dict[str, Any]
    grid_max_size: int = Field(default=160, ge=50, le=250)


def normalize_geojson_to_geometry(aoi_geojson: Dict[str, Any]) -> BaseGeometry:
    """
    Menerima GeoJSON:
    - Polygon
    - MultiPolygon
    - Feature
    - FeatureCollection dari Leaflet Draw
    """
    geojson_type = aoi_geojson.get("type")

    if geojson_type == "Feature":
        geometry = aoi_geojson.get("geometry")
        if not geometry:
            raise HTTPException(status_code=400, detail="Feature tidak punya geometry.")
        geom = shape(geometry)

    elif geojson_type == "FeatureCollection":
        features = aoi_geojson.get("features", [])
        if not features:
            raise HTTPException(status_code=400, detail="FeatureCollection kosong.")
        geometry = features[0].get("geometry")
        if not geometry:
            raise HTTPException(status_code=400, detail="Feature pertama tidak punya geometry.")
        geom = shape(geometry)

    else:
        geom = shape(aoi_geojson)

    if geom.is_empty:
        raise HTTPException(status_code=400, detail="AOI kosong.")

    if geom.geom_type not in ["Polygon", "MultiPolygon"]:
        raise HTTPException(
            status_code=400,
            detail=f"AOI harus Polygon/MultiPolygon, bukan {geom.geom_type}.",
        )

    if not geom.is_valid:
        geom = geom.buffer(0)

    if geom.is_empty or not geom.is_valid:
        raise HTTPException(status_code=400, detail="AOI tidak valid.")

    return geom


def estimate_bbox_area_km2(west: float, south: float, east: float, north: float) -> float:
    """
    Estimasi luas bbox dalam km².
    Ini bukan luas geodetik presisi, tapi cukup untuk limit performa backend.
    """
    lat_mid = (south + north) / 2
    km_per_degree_lat = 111.32
    km_per_degree_lon = 111.32 * math.cos(math.radians(lat_mid))

    width_km = abs(east - west) * km_per_degree_lon
    height_km = abs(north - south) * km_per_degree_lat

    return width_km * height_km


def validate_bounds(west: float, south: float, east: float, north: float) -> float:
    if west >= east or south >= north:
        raise HTTPException(status_code=400, detail="Bounds AOI tidak valid.")

    if not (-180 <= west <= 180 and -180 <= east <= 180):
        raise HTTPException(status_code=400, detail="Longitude harus di antara -180 sampai 180.")

    if not (-90 <= south <= 90 and -90 <= north <= 90):
        raise HTTPException(status_code=400, detail="Latitude harus di antara -90 sampai 90.")

    area_km2 = estimate_bbox_area_km2(west, south, east, north)

    if area_km2 > MAX_AOI_KM2:
        raise HTTPException(
            status_code=400,
            detail=(
                f"AOI terlalu besar: sekitar {area_km2:.2f} km². "
                f"Maksimal untuk versi ini {MAX_AOI_KM2:.2f} km²."
            ),
        )

    return area_km2


def fetch_dem_from_opentopography(
    dem_type: str,
    west: float,
    south: float,
    east: float,
    north: float,
) -> bytes:
    api_key = os.getenv("OPENTOPOGRAPHY_API_KEY")

    if not api_key:
        raise HTTPException(
            status_code=500,
            detail=(
                "OPENTOPOGRAPHY_API_KEY belum diset. "
                "Tambahkan API key OpenTopography sebagai Secret di Hugging Face Space."
            ),
        )

    params = {
        "demtype": dem_type,
        "south": south,
        "north": north,
        "west": west,
        "east": east,
        "outputFormat": "GTiff",
        "API_Key": api_key,
    }

    try:
        response = requests.get(OPEN_TOPO_URL, params=params, timeout=180)
    except requests.RequestException as exc:
        raise HTTPException(
            status_code=502,
            detail=f"Gagal request ke OpenTopography: {str(exc)}",
        )

    if response.status_code != 200:
        raise HTTPException(
            status_code=502,
            detail={
                "message": "OpenTopography mengembalikan error.",
                "status_code": response.status_code,
                "body_preview": response.text[:500],
            },
        )

    content_type = response.headers.get("content-type", "")
    if "text" in content_type.lower() and b"Error" in response.content[:1000]:
        raise HTTPException(
            status_code=502,
            detail={
                "message": "OpenTopography mengembalikan pesan error, bukan GeoTIFF.",
                "body_preview": response.text[:500],
            },
        )

    return response.content


def clean_array(arr: np.ndarray, nodata_value: Any) -> np.ndarray:
    arr = arr.astype("float32")

    if nodata_value is not None:
        arr[arr == nodata_value] = np.nan

    arr[~np.isfinite(arr)] = np.nan

    # Beberapa DEM bisa punya nilai ekstrem/nodata aneh.
    arr[arr < -500] = np.nan
    arr[arr > 10000] = np.nan

    return arr


def raster_to_statistics(arr: np.ndarray) -> Dict[str, Any]:
    valid = arr[np.isfinite(arr)]

    if valid.size == 0:
        raise HTTPException(status_code=422, detail="DEM hasil clip tidak punya nilai elevasi valid.")

    return {
        "cell_count": int(valid.size),
        "min_elevation": round(float(np.nanmin(valid)), 3),
        "max_elevation": round(float(np.nanmax(valid)), 3),
        "mean_elevation": round(float(np.nanmean(valid)), 3),
        "median_elevation": round(float(np.nanmedian(valid)), 3),
        "std_elevation": round(float(np.nanstd(valid)), 3),
        "p05_elevation": round(float(np.nanpercentile(valid, 5)), 3),
        "p95_elevation": round(float(np.nanpercentile(valid, 95)), 3),
    }


def downsample_grid(
    arr: np.ndarray,
    transform: rasterio.Affine,
    grid_max_size: int,
) -> Dict[str, Any]:
    rows, cols = arr.shape
    step = max(1, math.ceil(max(rows, cols) / grid_max_size))

    sampled = arr[::step, ::step]
    sampled_rows = list(range(0, rows, step))
    sampled_cols = list(range(0, cols, step))

    x_coords = []
    for col in sampled_cols:
        x_val, _ = xy(transform, 0, col, offset="center")
        x_coords.append(round(float(x_val), 7))

    y_coords = []
    for row in sampled_rows:
        _, y_val = xy(transform, row, 0, offset="center")
        y_coords.append(round(float(y_val), 7))

    z_values: List[List[Any]] = []
    for row in sampled:
        z_row = []
        for value in row:
            if np.isfinite(value):
                z_row.append(round(float(value), 3))
            else:
                z_row.append(None)
        z_values.append(z_row)

    return {
        "x": x_coords,
        "y": y_coords,
        "z": z_values,
        "rows": int(sampled.shape[0]),
        "cols": int(sampled.shape[1]),
        "downsample_step": int(step),
    }


def process_dem_request(payload: DEMRequest) -> Dict[str, Any]:
    dem_type = payload.dem_type.upper()

    if dem_type not in SUPPORTED_DEM_TYPES:
        raise HTTPException(
            status_code=400,
            detail={
                "message": "DEM type tidak didukung.",
                "supported_dem_types": SUPPORTED_DEM_TYPES,
            },
        )

    geom = normalize_geojson_to_geometry(payload.aoi_geojson)

    west, south, east, north = geom.bounds
    area_km2 = validate_bounds(west, south, east, north)

    dem_bytes = fetch_dem_from_opentopography(
        dem_type=dem_type,
        west=west,
        south=south,
        east=east,
        north=north,
    )

    try:
        with MemoryFile(dem_bytes) as memfile:
            with memfile.open() as src:
                # OpenTopography Global DEM umumnya WGS84 lon-lat.
                # AOI GeoJSON dari Leaflet juga lon-lat.
                clipped_image, clipped_transform = raster_mask(
                    src,
                    [mapping(geom)],
                    crop=True,
                    filled=True,
                )

                clipped_arr = clipped_image[0]
                cleaned = clean_array(clipped_arr, src.nodata)

                statistics = raster_to_statistics(cleaned)
                grid = downsample_grid(cleaned, clipped_transform, payload.grid_max_size)

                return {
                    "status": "success",
                    "dem_type": dem_type,
                    "dem_name": SUPPORTED_DEM_TYPES[dem_type],
                    "aoi": {
                        "bbox": {
                            "west": round(float(west), 7),
                            "south": round(float(south), 7),
                            "east": round(float(east), 7),
                            "north": round(float(north), 7),
                        },
                        "estimated_bbox_area_km2": round(float(area_km2), 3),
                    },
                    "raster": {
                        "crs": str(src.crs),
                        "width": int(cleaned.shape[1]),
                        "height": int(cleaned.shape[0]),
                        "nodata": None if src.nodata is None else float(src.nodata),
                    },
                    "statistics": statistics,
                    "grid": grid,
                }

    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(
            status_code=500,
            detail=f"Gagal membaca/memproses GeoTIFF: {str(exc)}",
        )


@app.get("/")
def root():
    return {
        "app": "GeoDEM Interpolation API",
        "status": "running",
        "message": "Backend is online",
        "version": "0.2.0",
    }


@app.get("/health")
def health():
    return {"status": "ok"}


@app.get("/dem/sources")
def dem_sources():
    return {
        "supported_dem_types": SUPPORTED_DEM_TYPES,
        "max_aoi_km2": MAX_AOI_KM2,
    }


@app.post("/dem/process")
def dem_process(payload: DEMRequest):
    return process_dem_request(payload)


@app.get("/dem/sample-tambora")
def dem_sample_tambora(dem_type: str = "SRTMGL1", grid_max_size: int = 140):
    """
    Real test endpoint: ambil DEM asli dari OpenTopography untuk area kecil Gunung Tambora.
    """
    sample_aoi = {
        "type": "Polygon",
        "coordinates": [
            [
                [117.970, -8.280],
                [118.030, -8.280],
                [118.030, -8.230],
                [117.970, -8.230],
                [117.970, -8.280],
            ]
        ],
    }

    payload = DEMRequest(
        dem_type=dem_type,
        aoi_geojson=sample_aoi,
        grid_max_size=grid_max_size,
    )

    return process_dem_request(payload)