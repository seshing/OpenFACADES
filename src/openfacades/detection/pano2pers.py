import os
import cv2
import ast
import math
import numpy as np
import pandas as pd
from PIL import Image
from tqdm import tqdm
from typing import Optional, List, Dict, Any

def xyz2lonlat(xyz: np.ndarray) -> np.ndarray:
    """
    Convert Cartesian coordinates (x, y, z) to longitude/latitude in radians.

    Args:
        xyz (np.ndarray): Array of shape (..., 3) representing x, y, z coordinates.

    Returns:
        np.ndarray: Array of shape (..., 2) with [longitude, latitude] in radians.
    """
    norm = np.linalg.norm(xyz, axis=-1, keepdims=True)
    xyz_norm = xyz / norm
    x = xyz_norm[..., 0:1]
    y = xyz_norm[..., 1:2]
    z = xyz_norm[..., 2:]

    lon = np.arctan2(x, z)
    lat = np.arcsin(y)
    return np.concatenate([lon, lat], axis=-1)

def lonlat2XY(lonlat: np.ndarray, shape: tuple) -> np.ndarray:
    """
    Convert longitude/latitude in radians to 2D equirectangular coordinates.

    Args:
        lonlat (np.ndarray): Array of shape (..., 2) with [longitude, latitude].
        shape (tuple): Shape of the original equirectangular image (height, width, channels).

    Returns:
        np.ndarray: Array of shape (..., 2) with [X, Y] pixel coordinates.
    """
    height, width = shape[0], shape[1]
    X = (lonlat[..., 0:1] / (2 * np.pi) + 0.5) * (width - 1)
    Y = (lonlat[..., 1:] / np.pi + 0.5) * (height - 1)
    return np.concatenate([X, Y], axis=-1)

def get_perspective(
    original_image: np.ndarray,
    FOV: float,
    THETA: float,
    PHI: float,
    height: float,
    width: float
) -> Image.Image:
    """
    Perform perspective transformation on an equirectangular image,
    simulating a camera pointed at (THETA, PHI) with a given FOV.

    Args:
        original_image (np.ndarray): The original image in RGB format.
        FOV (float): Field of View in degrees.
        THETA (float): Left/right angle in degrees.
        PHI (float): Up/down angle in degrees.
        height (float): The height of the output image in pixels.
        width (float): The width of the output image in pixels.

    Returns:
        Image.Image: A PIL Image object representing the perspective-cropped image.
    """
    width_int = max(1, int(round(width)))
    height_int = max(1, int(round(height)))

    f = 0.5 * width_int / math.tan(0.5 * math.radians(FOV))
    cx = (width_int - 1) / 2.0
    cy = (height_int - 1) / 2.0

    K = np.array([
        [f,   0, cx],
        [0,   f, cy],
        [0,   0,  1],
    ], dtype=np.float32)
    K_inv = np.linalg.inv(K)

    x_coords = np.arange(width_int, dtype=np.float32)
    y_coords = np.arange(height_int, dtype=np.float32)
    x_mesh, y_mesh = np.meshgrid(x_coords, y_coords)
    z = np.ones_like(x_mesh)

    xyz = np.stack([x_mesh, y_mesh, z], axis=-1) @ K_inv.T

    y_axis = np.array([0.0, 1.0, 0.0], dtype=np.float32)
    x_axis = np.array([1.0, 0.0, 0.0], dtype=np.float32)
    R1, _ = cv2.Rodrigues(y_axis * math.radians(THETA))
    R2, _ = cv2.Rodrigues((R1 @ x_axis) * math.radians(PHI))
    R = R2 @ R1

    xyz = xyz @ R.T
    lonlat = xyz2lonlat(xyz)
    XY = lonlat2XY(lonlat, shape=original_image.shape).astype(np.float32)

    persp = cv2.remap(
        original_image,
        XY[..., 0],
        XY[..., 1],
        interpolation=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_WRAP
    )
    return Image.fromarray(persp)

def calculate_dynamic_height(
    box_height: float,
    height: float,
    y_center: float,
    min_scale: float = 1.0,
    max_scale: float = 1.025
) -> float:
    
    """
    Dynamically adjusts the height based on the tangent of the upper portion
    of the bounding box angle.
    """
    
    box_height_degree_upper = (0.5 - y_center + (box_height / 2)) * 180
    tan_value = math.tan(math.radians(box_height_degree_upper))
    tan_normalized = tan_value / (1 + tan_value)
    height_scale = min_scale + (max_scale - min_scale) * tan_normalized
    return box_height * height * height_scale

def _find_image_file(pid: str, image_dir: str) -> Optional[str]:
    """
    Helper to locate the correct image file (.jpg, .jpeg or .png) for a given PID.
    Searches recursively in subfolders. Returns None if not found.
    """
    for root, _, files in os.walk(image_dir):
        for name in files:
            if os.path.splitext(name)[0] == str(pid) and os.path.splitext(name)[1].lower() in (".jpg", ".jpeg", ".png"):
                return os.path.join(root, name)
    return None

def find_wall_angle(img: np.ndarray, theta: float, FOV: float) -> tuple:
    """
    Find which way the wall seen at angle theta faces, from the straight lines in the image.
    Floors and window edges are horizontal lines that all run in the direction of the wall.

    Args:
        img (np.ndarray): The panorama in RGB format.
        theta (float): Left/right angle of the building in degrees.

    Returns:
        tuple: (angle the wall faces in degrees, true up direction of the camera)
    """
    size = 1000
    f = size / 2 / math.tan(math.radians(FOV / 2))
    view = np.array(get_perspective(img, FOV=FOV, THETA=theta, PHI=0, height=size, width=size))
    lines = cv2.createLineSegmentDetector().detect(cv2.cvtColor(view, cv2.COLOR_RGB2GRAY))[0]
    up = np.array([0.0, -1.0, 0.0])
    if lines is None:
        return theta, up

    # The plane through the camera and each line, described by its normal
    normals = []
    lengths = []
    for x1, y1, x2, y2 in lines.reshape(-1, 4):
        length = math.hypot(x2 - x1, y2 - y1)
        if length < size / 40:
            continue
        start = np.array([x1 - size / 2, y1 - size / 2, f])
        end = np.array([x2 - size / 2, y2 - size / 2, f])
        normal = np.cross(start, end)
        normals.append(normal / np.linalg.norm(normal))
        lengths.append(length)
    if len(normals) == 0:
        return theta, up
    normals = np.array(normals)
    lengths = np.array(lengths)

    # Vertical lines show how much the camera is tilted; repeat with stricter limits
    for limit in [0.35, 0.15, 0.05]:
        is_vertical = np.abs(normals @ up) < limit
        if is_vertical.sum() < 5:
            break
        up = np.linalg.svd(normals[is_vertical] * lengths[is_vertical][:, None])[2][-1]
        if up[1] > 0:
            up = -up
    # Cameras are not tilted more than 30 degrees, so a larger estimate is wrong
    if -up[1] < math.cos(math.radians(30)):
        up = np.array([0.0, -1.0, 0.0])

    # Try every direction and keep the one that most lines agree with
    is_vertical = np.abs(normals @ up) < 0.1
    normals = normals[~is_vertical]
    lengths = lengths[~is_vertical]
    best_score = 0
    best_angle = 0
    for angle in np.arange(-70, 70.5, 0.5):
        a = math.radians(angle)
        wall = np.array([math.cos(a), 0, -math.sin(a)])
        wall = wall - (wall @ up) * up
        score = (lengths * np.exp(-(normals @ wall / 0.015) ** 2)).sum()
        if score > best_score:
            best_score = score
            best_angle = angle
    # Turn the up direction from this view to the panorama
    t = math.radians(theta)
    up = np.array([up[0] * math.cos(t) + up[2] * math.sin(t), up[1], up[2] * math.cos(t) - up[0] * math.sin(t)])
    return theta + best_angle, up


def get_flat_facade(img: np.ndarray, box: list) -> Image.Image:
    """
    Turn a detected building into a flat, front-on facade image.

    Args:
        img (np.ndarray): The panorama in RGB format.
        box (list): [x_center, y_center, w, h] of the building, as detected.

    Returns:
        Image.Image: The facade as if seen from straight ahead.
    """
    img_height, img_width = img.shape[:2]
    x_center, y_center, box_width, box_height = box
    theta = (x_center - 0.5) * 360
    FOV = np.clip(box_width * 360, 30, 100)
    wall_angle, up = find_wall_angle(img, theta, FOV)

    # Directions of the wall: straight ahead, up and to the side
    a = math.radians(wall_angle)
    front = np.array([math.sin(a), 0, math.cos(a)])
    front = front - (front @ up) * up
    front = front / np.linalg.norm(front)
    side = np.cross(front, up)

    # Left and right edge on the wall, for a wall at distance 1
    center = theta - wall_angle
    left = np.clip(center - box_width * 180, -70, 70)
    right = np.clip(center + box_width * 180, -70, 70)

    # The box is highest where the wall is nearest, so measure top and bottom there
    a = math.radians(wall_angle + np.clip(0, left, right))
    edges = []
    for y in [y_center - box_height / 2, y_center + box_height / 2]:
        e = math.radians(np.clip((y - 0.5) * 180, -70, 70))
        point = np.array([math.cos(e) * math.sin(a), math.sin(e), math.cos(e) * math.cos(a)])
        edges.append((point @ up) / max(point @ front, 0.2))
    top, bottom = edges
    left = math.tan(math.radians(left))
    right = math.tan(math.radians(right))

    # Look up every point of the wall in the panorama
    step = max(2 * math.pi / img_width, (right - left) / 2000, (top - bottom) / 2000)
    x, y = np.meshgrid(np.arange(left, right, step), np.arange(top, bottom, -step))
    xyz = front + x[..., None] * side + y[..., None] * up
    XY = lonlat2XY(xyz2lonlat(xyz), shape=img.shape).astype(np.float32)
    flat = cv2.remap(img, XY[..., 0], XY[..., 1], interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_WRAP)
    return Image.fromarray(flat)

def save_bounding_boxes_as_images(
    all_results_path: str,
    image_dir: str,
    out_dir: str,
    max_fov: Optional[float] = None,
    flat: bool = False
) -> pd.DataFrame:
    
    """
    1) Reads bounding box metadata from `all_results_path` CSV.
    2) Locates and loads each image from `image_dir`.
    3) For each bounding box, applies perspective cropping.
    4) Saves the cropped image in `out_dir`.
    5) Returns a DataFrame summarizing the results.

    Args:
        all_results_path (str): Path to CSV containing columns:
            - 'pid': unique image identifier
            - 'building_id': building identifier
            - 'boxes': stringified list [x_center, y_center, w, h, ...]
        image_dir (str): Directory containing input images in .jpg, .jpeg or .png.
        out_dir (str): Output directory to store subfolder of cropped images.
        max_fov (float, optional): Cap horizontal view, keeping the detected center.
        flat (bool, optional): Also save a flat, front-on image of each building
            in 'flat_building', under the same image name.

    Returns:
        pd.DataFrame: Summary DataFrame with columns:
            - 'image_name'
            - 'pid'
            - 'building_id'
    """

    if max_fov is not None and not 0 < max_fov < 180:
        raise ValueError("max_fov must be between 0 and 180 degrees.")
    all_results = pd.read_csv(all_results_path, dtype={"pid": str, "building_id": str})
    building_dir = os.path.join(out_dir, "individual_building")
    os.makedirs(building_dir, exist_ok=True)

    flat_dir = os.path.join(out_dir, "flat_building")
    if flat:
        os.makedirs(flat_dir, exist_ok=True)

    all_data: List[Dict[str, Any]] = []
    pid_to_imgurl = {}
    
    for pid in all_results['pid'].unique():
        img_path = _find_image_file(pid, image_dir)
        if img_path is not None:
            pid_to_imgurl[pid] = img_path

    for _, row in tqdm(all_results.iterrows(), total=len(all_results), desc="Cropping building images"):
        pid = row["pid"]
        building_id = row["building_id"]
        boxes = ast.literal_eval(row["boxes"])  # e.g. [cx, cy, w, h, confidence]
        img_path = pid_to_imgurl.get(pid, None)
        if img_path is None:
            print(f"Image not found for PID: {pid}")
            continue

        img = cv2.imread(img_path)
        if img is None:
            print
            continue
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

        img_height, img_width, _ = img.shape

        x_center, y_center, box_width, box_height = map(float, boxes[:4])

        theta = int((x_center - 0.5) * 360)  
        phi = int((0.5 - y_center) * 180)    
        FOV = int(box_width * 360)

        dyn_height = calculate_dynamic_height(
            box_height=box_height,
            height=img_height,
            y_center=y_center
        )
        out_width = box_width * img_width
        if max_fov is not None and FOV > max_fov:
            # Preserve focal length and vertical view; discard only the sides.
            if FOV < 180:
                out_width *= math.tan(math.radians(max_fov / 2)) / math.tan(math.radians(FOV / 2))
            else:
                out_width = max_fov / 360 * img_width
            FOV = max_fov

        # Perspective crop
        cropped_image = get_perspective(
            original_image=img,
            FOV=FOV,
            THETA=theta,
            PHI=phi,
            height=dyn_height,
            width=out_width
        )

        out_filename = f"pid_{pid}_bdid_{building_id}.png"
        building_url = os.path.join(building_dir, out_filename)
        cropped_image.save(building_url)
        if flat:
            flat_image = get_flat_facade(img, [x_center, y_center, box_width, box_height])
            flat_image.save(os.path.join(flat_dir, out_filename))

        all_data.append({
            "image_name": out_filename,
            "pid": pid,
            "building_id": building_id,
        })

    result = pd.DataFrame(all_data, columns=["image_name", "pid", "building_id"])
    result.to_csv(os.path.join(out_dir, "individual_building.csv"), index=False)
    return result
