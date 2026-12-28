"""Process local Google or Baidu Street View panoramas using OpenFACADES."""
import argparse
import math
from pathlib import Path


def run_local(images, metadata, output="output", footprints=None, source="gsv", flat=False, model="groundingdino"):
    import geopandas as gpd
    import pandas as pd
    from shapely.geometry import box
    from openfacades.streetview import geo_aov_calculator
    from run import check_output, download_and_merge_buildings, run_object_detection, select_suitable_building_image

    if source not in ("gsv", "baidu"):
        raise ValueError("Source must be gsv or baidu.")
    images = Path(images)
    if not images.is_dir():
        raise ValueError("The image directory does not exist.")
    data = pd.read_csv(metadata, dtype={"pid": str})
    required = ["pid", "lat", "lng", "heading"]
    if not set(required).issubset(data.columns):
        raise ValueError("Street view metadata needs pid, lat, lng and heading (in radians).")
    data = data[required].copy()
    if data.empty or data.isna().any().any():
        raise ValueError("Street view metadata must contain complete image IDs and coordinates.")
    for column in ["lat", "lng", "heading"]:
        data[column] = pd.to_numeric(data[column], errors="raise")
    data["degree"] = 360 * data["heading"] / (2 * math.pi)
    if not (data.lat.between(-90, 90).all() and data.lng.between(-180, 180).all()
            and data.degree.between(0, 360).all()):
        raise ValueError("Invalid coordinates or heading values in Street view metadata.")
    if source == "baidu":
        data["degree"] = (data["degree"] - 90) % 360

    output = Path(output)
    check_output(output, [source, str(images), str(metadata), str(footprints), model])
    data_dir = output / "01_data"
    img_dir = output / "02_img"
    data_dir.mkdir(parents=True, exist_ok=True)
    img_dir.mkdir(parents=True, exist_ok=True)
    cleaned = data.rename(columns={"pid": "id", "degree": "computed_compass_angle"})
    cleaned_path = data_dir / "pids_urls_clean.csv"
    cleaned.to_csv(cleaned_path, index=False)

    # Surround the metadata points with a rectangle, expanded by 100 metres.
    points = gpd.GeoDataFrame(data, geometry=gpd.points_from_xy(data.lng, data.lat), crs="EPSG:4326")
    local = points.to_crs(points.estimate_utm_crs())
    left, bottom, right, top = local.total_bounds
    boundary = gpd.GeoSeries([box(left - 100, bottom - 100, right + 100, top + 100)], crs=local.crs)
    boundary = boundary.to_crs("EPSG:4326")
    boundary.to_file(data_dir / "bbox.geojson", driver="GeoJSON")

    footprint_path = data_dir / "footprint.geojson"
    if footprints:
        buildings = gpd.read_file(footprints)
        if "building_id" not in buildings.columns:
            buildings = buildings.rename(columns={"osmid": "building_id"})
        if "building_id" not in buildings.columns:
            raise ValueError("Building footprints need building_id or osmid.")
        buildings.to_crs("EPSG:4326").to_file(footprint_path, driver="GeoJSON")
    else:
        download_and_merge_buildings(boundary.total_bounds.tolist(), str(data_dir), overwrite=True)

    aov_path = data_dir / "aov.csv"
    aov_path.unlink(missing_ok=True)
    geo_aov_calculator(str(cleaned_path), str(footprint_path), buffer=30,
                       distance_between_points=2, out_dir=str(aov_path),
                       batch_size=20, max_workers=4)
    if pd.read_csv(aov_path).empty:
        print("No visible buildings found for these metadata points.")
        return
    run_object_detection(str(aov_path), str(img_dir), images_folder=str(images), flat=flat, model=model)
    if pd.read_csv(img_dir / "individual_building.csv").empty:
        print("No building images detected.")
        return
    select_suitable_building_image(str(img_dir))


def main():
    parser = argparse.ArgumentParser(description="Process local Google or Baidu Street View panoramas; no image downloading.")
    parser.add_argument("--source", choices=["gsv", "baidu"], default="gsv")
    parser.add_argument("--images", required=True, help="Directory containing <pid>.jpg/.jpeg/.png panoramas")
    parser.add_argument("--metadata", required=True, help="CSV containing pid, lat, lng, heading (radians)")
    parser.add_argument("--footprints", help="Optional local building footprints; otherwise download OSM + Overture")
    parser.add_argument("--flat", action="store_true", help="Also save flat, front-on facade images")
    parser.add_argument("--model", choices=["groundingdino", "owlv2", "sam3"], default="groundingdino", help="Building detection model")
    args = parser.parse_args()
    run_local(args.images, args.metadata, footprints=args.footprints, source=args.source, flat=args.flat, model=args.model)


if __name__ == "__main__":
    main()
