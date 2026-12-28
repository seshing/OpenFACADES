import os
import pandas as pd
from PIL import Image
import cv2
import numpy as np
import torch
from torchvision import transforms
from torchvision.models import resnet18
from transformers import AutoImageProcessor, Mask2FormerForUniversalSegmentation
from tqdm import tqdm

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
PLACES365_URL = "http://places2.csail.mit.edu/models_places365/wideresnet18_places365.pth.tar"
PLACES365_HASH = "f00745d59b9dd703863a5db3d9e28b63688397668cf73d9bffc13f1561dcb1c6"

def get_image_sizes(directory):
    data = []
    
    for item in os.listdir(directory):
        item_path = os.path.join(directory, item)
        if os.path.isfile(item_path) and item.lower().endswith(('.png', '.jpg', '.jpeg', '.tiff', '.bmp', '.gif')):
            try:
                with Image.open(item_path) as img:
                    width, height = img.size
                    file_size = os.path.getsize(item_path)
                    data.append({
                        'image_name': item,
                        'width': width,
                        'height': height,
                        'file_size': file_size
                    })
            except Exception as e:
                print(f"Error processing {item_path}: {e}")
    
    return pd.DataFrame(data)
   
def calculate_blur_score(image_path):
    try:
        # Read image in grayscale
        img = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
        if img is None:
            print(f"Failed to load image: {image_path}")
            return 0
        
        # Calculate Laplacian variance
        laplacian = cv2.Laplacian(img, cv2.CV_64F)
        blur_score = np.var(laplacian)
        return blur_score
    except Exception as e:
        print(f"Error calculating blur score for {image_path}: {e}")
        return 0

def check_blur_in_directory(directory):
    """
    Process all images in a directory and check if they are blurry.
    
    Args:
        directory: Path to directory containing images
        threshold: Blur score threshold (lower values indicate blurrier images)
        
    Returns:
        DataFrame: Contains filenames, blur scores, and blurry status
    """
    results = []
    
    for item in os.listdir(directory):
        item_path = os.path.join(directory, item)
        if os.path.isfile(item_path) and item.lower().endswith(('.png', '.jpg', '.jpeg', '.tiff', '.bmp', '.gif')):
            try:
                blur_score = calculate_blur_score(item_path)
                results.append({
                    'image_name': item,
                    'blur_score': blur_score
                })
            except Exception as e:
                print(f"Error processing {item_path}: {e}")
    
    return pd.DataFrame(results)

def segmantation(building_path, output_path):
    """Save the share of pixels of each class (Building, Wall, ...) as 'pixel_ratios.csv'."""
    model_name = "facebook/mask2former-swin-large-mapillary-vistas-semantic"
    processor = AutoImageProcessor.from_pretrained(model_name)
    model = Mask2FormerForUniversalSegmentation.from_pretrained(model_name).to(DEVICE).eval()

    data = []
    for item in tqdm(sorted(os.listdir(building_path)), desc="Segmenting images"):
        if not item.lower().endswith(('.png', '.jpg', '.jpeg')):
            continue
        img = Image.open(os.path.join(building_path, item)).convert('RGB')
        img.thumbnail((2048, 2048))  # Make very large images smaller to save memory
        inputs = processor(images=img, return_tensors="pt").to(DEVICE)
        with torch.no_grad():
            outputs = model(**inputs)
        size = [(img.height, img.width)]
        segmentation = processor.post_process_semantic_segmentation(outputs, target_sizes=size)[0]

        row = {'filename_key': os.path.splitext(item)[0]}
        labels, counts = np.unique(segmentation.cpu().numpy(), return_counts=True)
        for label, count in zip(labels, counts):
            row[model.config.id2label[int(label)]] = count / counts.sum()
        data.append(row)

    df = pd.DataFrame(data).fillna(0)
    df.to_csv(os.path.join(output_path, 'pixel_ratios.csv'), index=False)


def places365(building_path, output_path):
    """Classify each image as indoor or outdoor and save as 'results.csv'."""
    current_dir = os.path.dirname(os.path.abspath(__file__))
    weights_file = os.path.join(current_dir, "weights", "wideresnet18_places365.pth.tar")
    if not os.path.exists(weights_file):
        os.makedirs(os.path.dirname(weights_file), exist_ok=True)
        # The website has no https, so the file is checked with its hash
        torch.hub.download_url_to_file(PLACES365_URL, weights_file, hash_prefix=PLACES365_HASH)

    # The Places365 model is a ResNet18 without max pooling
    model = resnet18(num_classes=365)
    model.maxpool = torch.nn.Identity()
    model.avgpool = torch.nn.AvgPool2d(kernel_size=14, stride=1)
    weights = torch.load(weights_file, map_location="cpu", weights_only=False)['state_dict']
    model.load_state_dict({key.replace('module.', ''): value for key, value in weights.items()})
    model = model.to(DEVICE).eval()

    # In this file, each category is marked as 1 (indoor) or 2 (outdoor)
    io_file = os.path.join(current_dir, "data", "IO_places365.txt")
    io_labels = pd.read_csv(io_file, sep=' ', header=None)[1].to_numpy() - 1

    transform = transforms.Compose([
        transforms.PILToTensor(),
        transforms.Resize((224, 224)),
        transforms.ConvertImageDtype(torch.float),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])
    data = []
    for item in tqdm(sorted(os.listdir(building_path)), desc="Classifying images"):
        if not item.lower().endswith(('.png', '.jpg', '.jpeg')):
            continue
        img = Image.open(os.path.join(building_path, item)).convert('RGB')
        with torch.no_grad():
            outputs = model(transform(img).unsqueeze(0).to(DEVICE))
        # Vote with the ten most likely categories
        top10 = outputs[0].topk(10).indices.cpu().numpy()
        environment_type = 'indoor' if io_labels[top10].mean() < 0.5 else 'outdoor'
        data.append({'filename_key': os.path.splitext(item)[0], 'environment_type': environment_type})

    df = pd.DataFrame(data, columns=['filename_key', 'environment_type'])
    df.to_csv(os.path.join(output_path, 'results.csv'), index=False)


def filter_img_by_features(building_path, output_path, min_file_size=20000, min_building_ratio=0.15, max_wall_ratio=0.3, min_blur=30):
    """
    Filter images based on:
    1. Image file size (>= min_file_size)
    2. Building pixel ratio (>= min_building_ratio)
    3. Wall pixel ratio (<= max_wall_ratio)
    4. Environment type (outdoor only)
    5. Blur score (<= max_blur)
    
    Args:
        building_path: Directory with building images
        output_path: Directory with segmentation and classification results
        min_file_size: Minimum file size in bytes (default: 20KB)
        min_building_ratio: Minimum building ratio (default: 0.15)
        max_wall_ratio: Maximum wall ratio (default: 0.3)
        max_blur: Maximum blur score (default: 30)
        
    Returns:
        Set of building IDs that meet all criteria
    """
    
    if not os.path.exists(os.path.join(output_path, 'results.csv')):
        print("Running Places365 classification...")
        places365(building_path, output_path)
    
    places_df = pd.read_csv(
    os.path.join(output_path, 'results.csv'),
    usecols=['filename_key', 'environment_type']
    )
    outdoor_filtered = places_df[places_df['environment_type'] == 'outdoor']
    outdoor_filtered_keys = set(outdoor_filtered['filename_key'])
    
    if not os.path.exists(os.path.join(output_path, 'pixel_ratios.csv')):
        print("Running segmentation...")
        segmantation(building_path, output_path)

    segmentation_df = pd.read_csv(os.path.join(output_path, 'pixel_ratios.csv'))
    segmentation_df['Building'] = segmentation_df.get('Building', 0)
    segmentation_df['Wall'] = segmentation_df.get('Wall', 0)
    building_filtered = segmentation_df[segmentation_df['Building'] >= min_building_ratio]
    building_wall_filtered = building_filtered[building_filtered['Wall'] <= max_wall_ratio]
    segmentation_filtered_keys = set(building_wall_filtered['filename_key'])
    

    # Get image sizes and file information
    print("Getting image size...")
    all_sort = get_image_sizes(building_path)
    all_sort['filename_key'] = all_sort['image_name'].apply(lambda x: os.path.splitext(x)[0])
    filter_size_all = all_sort[all_sort['file_size'] >= min_file_size]
    filter_size_all.reset_index(drop=True, inplace=True)
    size_filtered_keys = set(filter_size_all['filename_key'])
    
    print("Evaluating bluriness...")
    blur_scores = check_blur_in_directory(building_path)
    blur_scores['filename_key'] = blur_scores['image_name'].apply(lambda x: os.path.splitext(x)[0])
    blur_filtered = blur_scores[blur_scores['blur_score'] > min_blur]
    blur_filtered_keys = set(blur_filtered['filename_key'])
    
    # Combine all filters
    final_filename_keys = size_filtered_keys.intersection(
        segmentation_filtered_keys, 
        outdoor_filtered_keys,
        blur_filtered_keys
    )
    print(f"{len(final_filename_keys)} images passed all filters from {len(all_sort)} total images.")
    
    return final_filename_keys