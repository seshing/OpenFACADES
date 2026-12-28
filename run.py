import os
import argparse

def parse_bbox(bbox_str: str) -> list[float]:
    trimmed = bbox_str.strip().strip("[]")

    parts = [x.strip() for x in trimmed.split(",")]
    if len(parts) != 4:
        raise ValueError("bbox must have exactly 4 values.")
    return [float(x) for x in parts]

def check_output(output_path, inputs):
    """
    Stop if the output folder already holds results of other inputs,
    because finished steps are skipped and would mix the two.
    """
    record = os.path.join(output_path, "inputs.txt")
    if os.path.exists(record):
        with open(record) as file:
            same = file.read() == str(inputs)
    else:
        same = not os.path.exists(os.path.join(output_path, "01_data"))
    if not same:
        raise ValueError(f"{output_path} holds results of other inputs, please move or delete it first.")
    os.makedirs(output_path, exist_ok=True)
    with open(record, "w") as file:
        file.write(str(inputs))

def download_and_merge_buildings(bbox, output_path, overwrite=False):
    """
    Download OSM and Overture building footprints for the given bbox,
    harmonize them, and save as GeoJSON.
    """
    from openfacades.footprint import BuildingDataDownloader, harmonize_buildings

    out_geojson = os.path.join(output_path, "footprint.geojson")
    
    if os.path.exists(out_geojson) and not overwrite:
        print(f"Building footprints file already exists, skipping: {out_geojson}")
        return
    
    print("=== Downloading OSM Buildings ===")
    downloader_osm = BuildingDataDownloader(source="osm")
    osm_data = downloader_osm.download_buildings(bbox)

    print("=== Downloading Overture Buildings ===")
    downloader_overture = BuildingDataDownloader(source="overture")
    overture_data = downloader_overture.download_buildings(bbox)

    print("=== Harmonizing Building Footprints ===")
    ham_gdf = harmonize_buildings(
        gdf_osm=osm_data,
        gdf_external=overture_data,  # or other external data with matching columns
        filter_by_area=20,
        filter_underground=True
    )
    
    ham_gdf.to_file(out_geojson, driver="GeoJSON")
    print(f"Saved harmonized footprints to: {out_geojson}")


def prepare_mly_metadata(bbox, output_path, mly_api_key):
    """
    Generate a bounding-box GeoJSON, then download Mapillary metadata
    (pano metadata only) into 'pids_urls.csv'.
    """
    from openfacades.streetview import bbox_to_geojson, process_metadata, download_mly_metadata

    print("=== Preparing Bounding Box GeoJSON ===")
    bbox_gdf = bbox_to_geojson(bbox)
    bbox_path = os.path.join(output_path, "bbox.geojson")
    bbox_gdf.to_file(bbox_path, driver="GeoJSON")

    print("=== Downloading MLY Metadata ===")
    download_mly_metadata(bbox, os.path.join(output_path, "pids_urls.csv"), mly_api_key)

    # Clean the raw metadata
    raw_csv = os.path.join(output_path, "pids_urls.csv")
    cleaned_csv = os.path.join(output_path, "pids_urls_clean.csv")
    print(f"=== Cleaning MLY Metadata ===\nFrom: {raw_csv}\nTo:   {cleaned_csv}")
    process_metadata(raw_csv, cleaned_csv)

    return cleaned_csv


def compute_and_filter_aov(cleaned_metadata, output_path):
    """
    Compute the AoV for each panorama and filter by constraints,
    then produce a CSV of selected panos ('pids_urls_select.csv').
    """
    from openfacades.streetview import geo_aov_calculator, filter_img_by_aov

    aov_csv_path = os.path.join(output_path, "aov.csv")
    if not os.path.exists(aov_csv_path):
        print("=== Computing AoV ===")
        geo_aov_calculator(
            img_metadata=cleaned_metadata,
            json_dir=os.path.join(output_path, "footprint.geojson"),
            buffer=30,
            distance_between_points=2,
            out_dir=aov_csv_path,
            batch_size=20,
            max_workers=4
        )
    else:
        print("AoV CSV already exists, skipping: ", aov_csv_path)

    print("=== Filtering AoV (by max/min) ===")
    out_select = os.path.join(output_path, "pids_urls_select.csv")
    filter_img_by_aov(
        aov_csv_path,
        cleaned_metadata,
        max_aov=130,
        min_aov=10,
        max_image_per_building=5,
        method='by_aov'
    ).to_csv(out_select, index=False)

    return aov_csv_path, out_select


def download_selected_images(output_path, path_pid, mly_api_key):
    """
    Download selected panorama images from the 'pids_urls_select.csv'.
    """
    from openfacades.streetview import download_mly_images

    print("=== Downloading Selected Panoramic Images ===")
    download_mly_images(path_pid, os.path.join(output_path, "mly_svi"))


def run_object_detection(aov_csv_path, output_path, images_folder=None, max_fov=None, flat=False, model="groundingdino"):
    """
    Run object detection on the downloaded 360 images,
    referencing the AoV CSV.
    """
    from openfacades.detection import GroundingDinoDetector

    print(f"=== Initializing detector ({model}) ===")
    detector = GroundingDinoDetector(model)

    print("=== Running Detection ===")
    detector.run_detection(
        geo_aov_csv=aov_csv_path,
        images_folder=images_folder or os.path.join(output_path, "mly_svi"),
        output_folder=output_path,
        max_aov=130,
        min_aov=10,
        adjust_angle=0.05,
        save_annotated_images=True,
        text_prompt="building",
        max_fov=max_fov,
        flat=flat
    )
    

def select_suitable_building_image(output_path):
    """
    Filter building images based on specific features
    """
    from openfacades.detection import filter_img_by_features
    import pandas as pd
    
    df = pd.read_csv(os.path.join(output_path, 'individual_building.csv'))
    bd_clean_path = os.path.join(output_path, 'individual_building_select.csv')
    if df.empty:
        print("No building images detected.")
        df.to_csv(bd_clean_path)
        return

    # Get suitable keys from feature filtering
    suitable_key = filter_img_by_features(
        os.path.join(output_path, 'individual_building'),
        output_path,
        min_file_size=20000,  # Bytes
        min_building_ratio=0.15,
        max_wall_ratio=0.3,
        min_blur=30
    )
    
    df[df['image_name'].apply(lambda x: x.split('.')[0] in suitable_key)].to_csv(bd_clean_path)
    


def main():
    # === Configuration / Parameters ===
    parser = argparse.ArgumentParser(description="Run the OpenFACADES pipeline...")
    parser.add_argument(
        "--bbox",
        type=parse_bbox,
        help="Bounding box coordinates [left, bottom, right, top]"
    )
    parser.add_argument("--api_key", type=str, help="Mapillary API key")
    parser.add_argument("--source", choices=["mly", "gsv"], default="mly")
    parser.add_argument("--images", help="Local GSV panorama directory")
    parser.add_argument("--metadata", help="Local GSV metadata CSV")
    parser.add_argument("--footprints", help="Optional local GSV building footprints")
    parser.add_argument("--flat", action="store_true", help="Also save flat, front-on facade images")
    parser.add_argument("--model", choices=["groundingdino", "owlv2", "sam3"], default="groundingdino", help="Building detection model")

    args = parser.parse_args()
    
    if args.source == "gsv":
        if not args.images or not args.metadata:
            parser.error("GSV requires --images and --metadata.")
        from run_local import run_local
        run_local(args.images, args.metadata, footprints=args.footprints, flat=args.flat, model=args.model)
        return
    if not args.bbox or not args.api_key:
        parser.error("Mapillary requires --bbox and --api_key.")

    bbox = args.bbox
    mly_api_key = args.api_key
    
    output_path = os.path.join(os.getcwd(), "output")
    output_data_path = os.path.join(output_path, '01_data')
    output_img_path = os.path.join(output_path, '02_img')
    check_output(output_path, [bbox, args.model])
    os.makedirs(output_data_path, exist_ok=True)
    os.makedirs(output_img_path, exist_ok=True)

    # === 1) Download + Merge Building Footprints ===
    download_and_merge_buildings(bbox, output_data_path)

    # === 2) Prepare MLY Metadata ===
    cleaned_csv = prepare_mly_metadata(bbox, output_data_path, mly_api_key)

    # === 3) Compute + Filter AoV ===
    aov_csv_path, out_select = compute_and_filter_aov(cleaned_csv, output_data_path)

    # === 4) Download Panoramic Images (selected) ===
    download_selected_images(output_img_path, out_select, mly_api_key)

    # === 5) Run Building Detection ===
    run_object_detection(aov_csv_path, output_img_path, flat=args.flat, model=args.model)
    
    # === 6) Filter Building Image by Features ===
    select_suitable_building_image(output_img_path)


if __name__ == "__main__":
    main()