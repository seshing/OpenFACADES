import os
import math
import time
import requests
import pandas as pd
import mapbox_vector_tile
from concurrent.futures import ThreadPoolExecutor
from tqdm import tqdm


def request_mly(url, params=None, api_key=None):
    """
    Send a request to Mapillary and try again if it fails.
    The error does not show the URL, because it can contain the API key.
    """
    headers = {"Authorization": f"OAuth {api_key}"} if api_key else None
    for i in range(4):
        try:
            response = requests.get(url, params=params, headers=headers, timeout=60)
            status = response.status_code
        except requests.RequestException:
            status = "no connection"
        if status == 200:
            return response
        if status in (400, 401, 403, 404):
            break
        time.sleep(2 ** i)
    if status in (401, 403):
        raise RuntimeError(f"Mapillary refused the request ({status}), please check the API key.")
    raise RuntimeError(f"Mapillary request failed ({status}).")


def find_panoramas(bbox, api_key):
    """
    Find the IDs of all panoramas in the bounding box [left, bottom, right, top],
    using the Mapillary map tiles at zoom level 14.
    """
    left, bottom, right, top = bbox
    n = 2 ** 14
    x_min = (left + 180) / 360 * n
    x_max = (right + 180) / 360 * n
    y_min = (1 - math.asinh(math.tan(math.radians(top))) / math.pi) / 2 * n
    y_max = (1 - math.asinh(math.tan(math.radians(bottom))) / math.pi) / 2 * n

    pids = set()
    for x in range(int(x_min), int(x_max) + 1):
        for y in range(int(y_min), int(y_max) + 1):
            url = f"https://tiles.mapillary.com/maps/vtp/mly1_public/2/14/{x}/{y}"
            tile = request_mly(url, params={"access_token": api_key}).content
            tile = mapbox_vector_tile.decode(tile, default_options={"y_coord_down": True})
            if "image" not in tile:
                continue
            extent = tile["image"]["extent"]
            for feature in tile["image"]["features"]:
                if not feature["properties"].get("is_pano"):
                    continue
                px, py = feature["geometry"]["coordinates"]
                if x_min <= x + px / extent <= x_max and y_min <= y + py / extent <= y_max:
                    pids.add(str(feature["properties"]["id"]))
    return sorted(pids)


def download_mly_metadata(bbox, output_csv, api_key):
    """Download the metadata of all panoramas in the bounding box and save as CSV."""
    columns = ["id", "computed_compass_angle", "quality_score", "computed_geometry",
               "captured_at", "camera_type", "thumb_2048_url"]
    pids = find_panoramas(bbox, api_key)
    print(f"Found {len(pids)} panoramas.")

    data = []
    for i in tqdm(range(0, len(pids), 200), desc="Downloading metadata"):
        params = {"ids": ",".join(pids[i:i + 200]), "fields": ",".join(columns)}
        response = request_mly("https://graph.mapillary.com", params, api_key)
        data.extend(response.json().values())

    df = pd.DataFrame(data, columns=columns)
    df = df.rename(columns={"thumb_2048_url": "url"})
    df.to_csv(output_csv, index=False)


def download_mly_images(metadata_csv, output_folder):
    """Download the panoramas listed in the metadata CSV as {id}.jpg, skipping existing files."""
    os.makedirs(output_folder, exist_ok=True)
    metadata = pd.read_csv(metadata_csv, dtype={"id": str}).drop_duplicates("id")

    def download(pid, url):
        path = os.path.join(output_folder, f"{pid}.jpg")
        if not os.path.exists(path):
            try:
                image = request_mly(url).content
            except RuntimeError:
                return False
            with open(path, "wb") as file:
                file.write(image)
        return True

    with ThreadPoolExecutor(max_workers=8) as executor:
        done = list(tqdm(executor.map(download, metadata["id"], metadata["url"]),
                         total=len(metadata), desc="Downloading panoramas"))
    print(f"Downloaded {sum(done)} of {len(metadata)} panoramas.")
    if len(done) > 0 and sum(done) == 0:
        raise RuntimeError("No panoramas were downloaded, please check the network.")
