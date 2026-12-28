"""Check the images handed to the detection model; the model itself is mocked."""
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd
from PIL import Image

from openfacades.detection.detector import GroundingDinoDetector


class DetectorTests(unittest.TestCase):
    def detect(self, colour, buildings):
        """Return the crops, as RGB arrays, that the model receives for one plain panorama."""
        crops = []

        def predict(image, *args):
            crops.append(np.array(image))
            return [[10, 90, 70, 270]], [.9]

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / 'images').mkdir()
            Image.new('RGB', (720, 360), colour).save(root / 'images/1.png')
            pd.DataFrame([{'pid': '1', 'building_id': str(i), 'compass_angle': 0, 'left_angle_geo': 340,
                           'right_angle_geo': 20, 'aov_geo': 40} for i in range(buildings)]
                         ).to_csv(root / 'aov.csv', index=False)
            detector = object.__new__(GroundingDinoDetector)
            detector.model_name = 'groundingdino'
            with patch.object(detector, 'predict', side_effect=predict):
                detector.run_detection(str(root / 'aov.csv'), str(root / 'images'), str(root / 'out'))
            annotated = np.array(Image.open(root / 'out/annotated_img/1.png'))
            self.assertTrue((annotated != colour).any())
        return crops

    def test_boxes_are_not_drawn_on_the_image_used_for_the_next_building(self):
        crops = self.detect((90, 90, 90), 3)
        self.assertEqual(len(crops), 3)
        for crop in crops:
            self.assertTrue((crop == 90).all())

    def test_model_receives_rgb(self):
        self.assertEqual(self.detect((200, 100, 0), 1)[0][0, 0].tolist(), [200, 100, 0])

    def test_neighbours_are_removed_with_the_map(self):
        # The building spans 100 to 200 on the map, in a crop 300 pixels wide
        def pick(boxes, logits):
            return GroundingDinoDetector.filter_boxes_based_on_conditions(boxes, logits, 300, 100, .35)
        row, building, neighbour = [0, 0, 290, 90], [95, 0, 205, 90], [210, 0, 290, 90]
        self.assertEqual(pick([row, building, neighbour], [.8, .3, .3]), (building, .3))
        self.assertEqual(pick([row, neighbour], [.8, .3]), (row, .8))
        # A box is never made wider, and a low score alone does not find a building
        self.assertEqual(pick([[130, 0, 170, 90], building], [.8, .3]), ([130, 0, 170, 90], .8))
        self.assertIsNone(pick([building], [.3]))


if __name__ == '__main__':
    unittest.main()
