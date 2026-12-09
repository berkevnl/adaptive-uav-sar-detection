"""pipeline.py içindeki model gerektirmeyen mantığın testleri (karo yerleşimi).

Çalıştırma (proje kökünden):  python -m unittest discover -s tests -v
"""
import os
import sys
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "scripts"))

from pipeline import STRIDE, TILE, tile_starts  # noqa: E402


class TileStartsTests(unittest.TestCase):
    def test_known_sizes(self):
        self.assertEqual(tile_starts(1080), [0, 440])            # SARD yüksekliği
        self.assertEqual(tile_starts(1920), [0, 512, 1024, 1280])  # SARD genişliği
        self.assertEqual(tile_starts(640), [0])                  # tam bir karo

    def test_frame_smaller_than_one_tile(self):
        self.assertEqual(tile_starts(480), [0])

    def test_tiles_cover_the_whole_axis_without_gaps(self):
        for total in (640, 641, 700, 1080, 1280, 1920, 2250, 3000, 4000):
            starts = tile_starts(total)
            self.assertEqual(starts[0], 0)
            self.assertGreaterEqual(starts[-1] + TILE, total)    # son karo kenara ulaşır
            for a, b in zip(starts, starts[1:]):
                self.assertLess(b - a, TILE)                     # ardışık karolar arasında boşluk yok
                self.assertLessEqual(b - a, STRIDE)              # adım hiçbir zaman STRIDE'ı aşmaz
            self.assertEqual(len(starts), len(set(starts)))      # aynı karo iki kez yok


if __name__ == "__main__":
    unittest.main()
