"""Check that a wall seen from the side is turned into a flat image."""
import math
import unittest

import cv2
import numpy as np

from openfacades.detection.pano2pers import find_wall_angle, get_flat_facade


def draw_panorama(wall_angle, width=2048):
    """Draw a wall with a grid of windows, 10 m away from the camera, that faces wall_angle."""
    height = width // 2
    lon = (np.arange(width) / (width - 1) - 0.5) * 360 - wall_angle
    lat = np.radians((0.5 - np.arange(height) / (height - 1)) * 180)
    lon, lat = np.meshgrid(np.radians(lon), lat)
    x = 10 * np.tan(lon)
    y = 10 * np.tan(lat) / np.cos(lon)
    wall = (np.cos(lon) > 0) & (np.abs(x) < 20) & (y > -2) & (y < 10)
    window = wall & (x % 3 > 1.5) & (y % 3 > 1.5)
    img = np.full((height, width, 3), 200, np.uint8)
    img[wall] = 150
    img[window] = 40
    return img


class FlatTests(unittest.TestCase):
    def test_wall_angle(self):
        for angle in (-30, 0, 25):
            found, _ = find_wall_angle(draw_panorama(angle), theta=0, FOV=80)
            self.assertAlmostEqual(found, angle, delta=3)

    def test_windows_are_straight(self):
        flat = np.array(get_flat_facade(draw_panorama(25), [0.5, 0.45, 0.2, 0.15]))[:, :, 0]
        rows = (flat[:, 20:-20] < 95).mean(axis=1)
        # Each row shows either windows or only wall, never a sloping mix of both
        self.assertLess(((rows > 0.1) & (rows < 0.35)).mean(), 0.1)
        self.assertGreater((rows > 0.35).mean(), 0.2)

    def test_spire_does_not_tilt_the_camera(self):
        img = np.zeros((1024, 2048, 3), np.uint8)
        for x in range(-40, 41, 20):
            cv2.line(img, (1024, 350), (1024 + x, 600), (255, 255, 255), 3, cv2.LINE_AA)
        _, up = find_wall_angle(img, theta=0, FOV=60)
        self.assertEqual(up.tolist(), [0, -1, 0])


if __name__ == '__main__':
    unittest.main()
