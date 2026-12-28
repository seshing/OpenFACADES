import os
import cv2
import csv
import math
import warnings
import random

import torch
import pandas as pd
from PIL import Image
from tqdm import tqdm

from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor, Sam3Model, Sam3Processor
from .pano2pers import save_bounding_boxes_as_images, _find_image_file

# Suppress unhelpful warnings
warnings.filterwarnings('ignore', category=UserWarning)
warnings.filterwarnings('ignore', category=FutureWarning)

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# Model name: (Hugging Face name, score to find a building, lower score to separate it from its neighbours)
MODELS = {
    "groundingdino": ("IDEA-Research/grounding-dino-tiny", 0.35, 0.25),
    "owlv2": ("google/owlv2-large-patch14-ensemble", 0.2, 0.1),
    "sam3": ("facebook/sam3", 0.5, 0.3)
}

class GroundingDinoDetector:
    """
    A class to handle loading GroundingDINO (or OWLv2, SAM 3) from Hugging Face,
    and detecting bounding boxes on images based on textual prompts.
    """

    def __init__(self, model: str = "groundingdino", config_path=None, weights_url=None):
        """
        Load the model, it is downloaded the first time.

        Args:
            model (str): "groundingdino", "owlv2" or "sam3". Defaults to "groundingdino".
            config_path, weights_url: Not used anymore, kept for existing code.
        """
        self.model_name = model
        name = MODELS[model][0]
        if model == "sam3":
            try:
                self.processor = Sam3Processor.from_pretrained(name)
                self.model = Sam3Model.from_pretrained(name).to(DEVICE).eval()
            except OSError:
                raise RuntimeError("SAM 3 could not be loaded. Request access at https://huggingface.co/facebook/sam3, "
                                   "then run: hf auth login")
        else:
            self.processor = AutoProcessor.from_pretrained(name)
            self.model = AutoModelForZeroShotObjectDetection.from_pretrained(name).to(DEVICE).eval()

    def predict(self, image, text_prompt, box_threshold, text_threshold):
        """Return the boxes [x1, y1, x2, y2] in pixels and their scores."""
        text = text_prompt if self.model_name == "sam3" else [[text_prompt]]
        inputs = self.processor(images=image, text=text, return_tensors="pt").to(DEVICE)
        with torch.no_grad():
            outputs = self.model(**inputs)
        size = [(image.height, image.width)]
        if self.model_name == "sam3":
            results = self.processor.post_process_object_detection(outputs, threshold=box_threshold, target_sizes=size)[0]
        elif self.model_name == "owlv2":
            results = self.processor.post_process_grounded_object_detection(
                outputs, threshold=box_threshold, target_sizes=size)[0]
        else:
            results = self.processor.post_process_grounded_object_detection(
                outputs, threshold=box_threshold, text_threshold=text_threshold, target_sizes=size)[0]
        return results["boxes"].tolist(), results["scores"].tolist()

    @staticmethod
    def generate_random_color():
        """Generate a random BGR color for bounding boxes."""
        return [random.randint(0, 255) for _ in range(3)]

    @staticmethod
    def filter_boxes_based_on_conditions(boxes, logits, crop_width, margin, box_threshold):
        """
        Find the box that contains the center of the crop with the highest confidence.
        It may include neighbours, so take the box inside it that is closest to the
        building on the map, which spans from margin to crop_width - margin.

        Returns: (box, logit), or None if no building is found
        """
        central_x = crop_width / 2
        found = [
            i for i, box in enumerate(boxes)
            if logits[i] >= box_threshold and box[0] <= central_x <= box[2]
        ]
        if not found:
            return None
        left, _, right, _ = boxes[max(found, key=lambda i: logits[i])]

        def map_overlap(i):
            x1, _, x2, _ = boxes[i]
            shared = min(x2, crop_width - margin) - max(x1, margin)
            return shared / (x2 - x1 + crop_width - 2 * margin - shared)

        inside = [
            i for i, (x1, _, x2, _) in enumerate(boxes)
            if x2 - x1 <= right - left and min(x2, right) - max(x1, left) >= 0.9 * (x2 - x1)
        ]
        best = max(inside, key=map_overlap)
        return boxes[best], logits[best]

    def run_detection(
        self,
        geo_aov_csv: str,
        images_folder: str,
        output_folder: str,
        max_aov=130, 
        min_aov=10,
        box_threshold: float = None,
        adjust_angle: float = 0.0,
        text_threshold: float = 0.3,
        save_annotated_images: bool = True,
        text_prompt: str = "building",
        max_fov=None,
        flat=False
    ):
        """
        Main method to detect buildings (or any text prompt) in images using
        bounding boxes from the model, filtered by AoV geometry from CSV.

        Args:
            geo_aov_csv (str): Path to CSV containing fields:
            pid, building_id, left_angle_image, right_angle_image, ...
            images_folder (str): Folder with {pid}.png images.
            output_folder (str): Folder to save results (annotated images, CSV).
            max_aov (int, optional): Maximum angle of view to filter. Default=130
            min_aov (int, optional): Minimum angle of view to filter. Default=10
            box_threshold (float, optional): Box threshold to find a building. Default=None (the one in MODELS)
            adjust_angle (float, optional): Extra fraction of image width to expand crop. Default=0.0
            save_annotated_images (bool, optional): Whether to save annotated images. Default=True
            text_prompt (str, optional): Detection prompt text. Default="building"
            flat (bool, optional): Whether to also save flat, front-on facades. Default=False

        Returns:
            None. Saves 'detected_buildings.csv' and annotated images (if opted).
        """

        _, default_threshold, low_threshold = MODELS[self.model_name]
        box_threshold = box_threshold or default_threshold

        # Load the CSV with AoV geometry
        geo_aov = pd.read_csv(geo_aov_csv, dtype={"pid": str, "building_id": str})
        geo_aov['pid'] = geo_aov['pid'].astype(str)
        geo_aov['left_angle_image'] = (geo_aov['left_angle_geo'] - geo_aov['compass_angle'] + 180) % 360
        geo_aov['right_angle_image'] = (geo_aov['right_angle_geo'] - geo_aov['compass_angle'] + 180) % 360
        geo_aov = geo_aov[(geo_aov['aov_geo'] > min_aov) & (geo_aov['aov_geo'] < max_aov)]  # Filter AoV based on min and max values
        
        # Prepare sets of PIDs
        pid_all = self._check_id(images_folder)
        
        file_path = os.path.join(output_folder, "building_bbox.csv")
        file_exists = os.path.isfile(file_path)
        already_id = set()
        if file_exists:
            already_id = set(pd.read_csv(file_path, dtype={'pid': str})['pid'].unique())
        remaining_pid = (pid_all & set(geo_aov["pid"])) - already_id
        os.makedirs(output_folder, exist_ok=True)
        if not file_exists:
            with open(file_path, "w", newline="") as file:
                csv.writer(file).writerow(["pid", "building_id", "boxes"])
            file_exists = True
        print(f"Found {len(pid_all)} images total in {images_folder}, {len(remaining_pid)} remain to process.")
        
        # Create a DataFrame of 'pid' and 'image_url' based on 'remaining_pid'
        img_data = []
        for pid in remaining_pid:
            img_path = _find_image_file(pid, images_folder)
            if img_path is not None and os.path.exists(img_path):
                img_data.append({'pid': pid, 'image_url': img_path})
                
        img_df = pd.DataFrame(img_data, columns=["pid", "image_url"])
        
        # Main detection loop
        for pid in tqdm(remaining_pid, desc="Processing images", dynamic_ncols=True, leave=False):
            img_row = img_df[img_df['pid'] == pid]
            if img_row.empty:
                continue
            img_path = img_row.iloc[0]['image_url']
            if not os.path.exists(img_path):
                continue
            img = cv2.imread(img_path)
            if img is None:
                print(f"No image found for PID: {pid}")
                continue

            # Draw on a copy, so the next building is detected on a clean image
            annotated_img = img.copy()
            img_geo_aov = geo_aov[geo_aov['pid'] == pid]

            for _, row in img_geo_aov.iterrows():
                building_id = row['building_id']
                left_bd = row.get('left_angle_image', float("nan"))
                right_bd = row.get('right_angle_image', float("nan"))
                if math.isnan(left_bd) or math.isnan(right_bd):
                    continue

                img_height, img_width = img.shape[:2]
                color = self.generate_random_color()

                # Keep the crop continuous when it crosses 0°/360°.
                if right_bd < left_bd:
                    right_bd += 360
                x_left = int(left_bd * img_width / 360 - adjust_angle * img_width)
                x_right = int(right_bd * img_width / 360 + adjust_angle * img_width)
                crop_width = min(x_right - x_left, img_width)
                if crop_width <= 0:
                    continue

                x_left %= img_width
                x_right = x_left + crop_width
                if x_right > img_width:
                    cropped_image = cv2.hconcat([
                        img[:, x_left:], img[:, :x_right - img_width]
                    ])
                else:
                    cropped_image = img[:, x_left:x_right]
                pil_image = Image.fromarray(cv2.cvtColor(cropped_image, cv2.COLOR_BGR2RGB))

                # Predict boxes
                
                try:
                    boxes, logits = self.predict(
                        pil_image, text_prompt, min(low_threshold, box_threshold), text_threshold)
                except Exception as e:
                    print(f"Error processing image {img_path} and building id {building_id}: {e}")
                    continue

                # Filter boxes
                result = self.filter_boxes_based_on_conditions(
                    boxes, logits, crop_width, adjust_angle * img_width, box_threshold)
                if result is None:
                    continue

                box, conf = result
                x1, y1, x2, y2 = map(int, [box[0] + x_left, box[1], box[2] + x_left, box[3]])

                # Draw a seam-crossing box on both sides of the panorama.
                if x1 >= img_width:
                    x1 -= img_width
                    x2 -= img_width
                if x2 > img_width:
                    cv2.rectangle(annotated_img, (x1, y1), (img_width - 1, y2), color, 2)
                    cv2.rectangle(annotated_img, (0, y1), (x2 - img_width, y2), color, 2)
                else:
                    cv2.rectangle(annotated_img, (x1, y1), (x2, y2), color, 2)
                text = f"ID: {building_id}, Conf: {conf:.2f}"
                cv2.putText(annotated_img, text, (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)

                # Convert to normalized coords
                cx = ((x1 + x2) / 2) % img_width
                cy = (y1 + y2) / 2
                w = x2 - x1
                h = y2 - y1
                normalized_box = [
                    cx / img_width,
                    cy / img_height,
                    w / img_width,
                    h / img_height,
                    conf
                ]

                # Write to CSV
                with open(file_path, 'a', newline='') as file:
                    writer = csv.writer(file)
                    if not file_exists:
                        writer.writerow(["pid", "building_id", "boxes"])
                        file_exists = True  # Update the flag after writing the header
                    writer.writerow([pid, building_id, normalized_box])

            # Save annotated image if requested
            if save_annotated_images:
                os.makedirs(output_folder, exist_ok=True)
                annotated_dir = os.path.join(output_folder, "annotated_img")
                if save_annotated_images:
                    os.makedirs(annotated_dir, exist_ok=True)
                
                save_path = os.path.join(annotated_dir, f"{pid}.png")
                cv2.imwrite(save_path, annotated_img)
                
        save_bounding_boxes_as_images(file_path, 
                                      images_folder,
                                      output_folder, max_fov=max_fov, flat=flat)

        print(f"Processing complete. Results saved in {output_folder}.")

    @staticmethod
    def _check_id(folder):
        """
        Retrieve set of IDs from files in the specified folder, i.e., the
        file's stem without extension. Skips hidden files.
        """
        if not os.path.exists(folder):
            return set()
        return {
            os.path.splitext(name)[0]
            for root, _, files in os.walk(folder)
            for name in files
            if not name.startswith('.') and os.path.isfile(os.path.join(root, name))
        }