"""Bozulma analizi ve kural tabanlı seçim için birim testleri.

Çalıştırma (proje kökünden):  python -m unittest discover -s tests -v
Veri setine ihtiyaç yoktur; testler yapay görüntülerle çalışır.
"""
import os
import sys
import unittest

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "scripts"))

from evaluation.tune_thresholds import classify as classify_vectorized  # noqa: E402
from imgproc.analyze import analyze  # noqa: E402
from imgproc.degrade import add_haze, add_low_light  # noqa: E402
from imgproc.select_enhancement import (  # noqa: E402
    DARK, HAZE, NET, THRESHOLDS, EnhancementSelector, classify_frame)

SIZE = 160


def solid(b, g, r):
    """Tek renkli kare (BGR, uint8)."""
    return np.full((SIZE, SIZE, 3), (b, g, r), np.uint8)


def textured(base, seed=0):
    """Taban parlaklığın etrafında hafif gürültülü kare (kenar enerjisi sıfır olmasın diye)."""
    noise = np.random.default_rng(seed).integers(-12, 13, (SIZE, SIZE, 3))
    return np.clip(base + noise, 0, 255).astype(np.uint8)


# Bilinen sınıflı yapay kareler: parlak gri = sis, çok koyu = karanlık, renkli orta ton = net.
HAZY = solid(190, 190, 190)
DARKFRAME = solid(5, 5, 5)
CLEAR = solid(25, 130, 80)


class AnalyzeTests(unittest.TestCase):
    def test_returns_four_measures_in_unit_range(self):
        result = analyze(textured(120))
        self.assertEqual(set(result), {"mean", "std", "dark", "low"})
        for value in result.values():
            self.assertGreaterEqual(value, 0.0)
            self.assertLessEqual(value, 1.0)

    def test_measures_follow_expected_direction(self):
        haze, dark, clear = analyze(HAZY), analyze(DARKFRAME), analyze(CLEAR)
        self.assertGreater(haze["dark"], clear["dark"])   # sis karanlık kanalı yükseltir
        self.assertLess(dark["low"], clear["low"])        # karanlıkta alt uç siyaha yakındır

    def test_does_not_modify_input(self):
        img = textured(120)
        before = img.copy()
        analyze(img)
        self.assertTrue(np.array_equal(img, before))


class RuleTests(unittest.TestCase):
    def test_known_frames(self):
        self.assertEqual(classify_frame(analyze(HAZY)), HAZE)
        self.assertEqual(classify_frame(analyze(DARKFRAME)), DARK)
        self.assertEqual(classify_frame(analyze(CLEAR)), NET)

    def test_haze_wins_when_both_conditions_hold(self):
        # Kural sırası: önce sis, sonra karanlık
        both = {"dark": THRESHOLDS["t_haze"] + 0.1, "low": THRESHOLDS["t_black"] - 0.01}
        self.assertEqual(classify_frame(both), HAZE)

    def test_scalar_rule_matches_vectorized_rule(self):
        # select_enhancement ve tune_thresholds aynı kuralı iki yerde yazıyor; ayrışmamalı.
        rng = np.random.default_rng(1)
        dark, low = rng.random(500), rng.random(500) * 0.3
        numbered = classify_vectorized(dark, low, THRESHOLDS["t_haze"], THRESHOLDS["t_black"])
        names = {0: NET, 1: HAZE, 2: DARK}
        for d, l, n in zip(dark, low, numbered):
            self.assertEqual(classify_frame({"dark": d, "low": l}), names[n])


class HysteresisTests(unittest.TestCase):
    def classes(self, frames):
        selector = EnhancementSelector()
        return [selector.process(f)[1]["class"] for f in frames]

    def test_first_frame_is_accepted_immediately(self):
        self.assertEqual(self.classes([HAZY]), [HAZE])

    def test_switch_happens_on_fifth_consecutive_frame(self):
        result = self.classes([CLEAR] * 3 + [HAZY] * 6)
        self.assertEqual(result[:3], [NET] * 3)
        self.assertEqual(result[3:7], [NET] * 4)   # 4 ardışık sisli kare: henüz değişmez
        self.assertEqual(result[7], HAZE)          # 5. ardışık karede değişir

    def test_single_odd_frame_is_ignored(self):
        result = self.classes([CLEAR] * 3 + [DARKFRAME] + [CLEAR] * 3)
        self.assertEqual(set(result), {NET})

    def test_interrupted_streak_restarts(self):
        # 3 sisli + 1 net + 3 sisli: ardışık 5'e hiç ulaşmaz
        result = self.classes([CLEAR] + [HAZY] * 3 + [CLEAR] + [HAZY] * 3)
        self.assertEqual(set(result), {NET})


class ProcessTests(unittest.TestCase):
    def test_clear_frame_is_returned_unchanged(self):
        out, info = EnhancementSelector().process(CLEAR)
        self.assertIs(out, CLEAR)
        self.assertEqual(info["method"], "yok")

    def test_haze_uses_fast_dcp_and_dark_uses_lab_clahe(self):
        _, info = EnhancementSelector(edge_min_ratio=0.0).process(textured(190))
        self.assertEqual(info["method"], "fast_dcp")
        _, info = EnhancementSelector(edge_min_ratio=0.0).process(textured(5))
        self.assertEqual(info["method"], "lab_clahe")

    def test_edge_check_falls_back_to_raw_frame(self):
        frame = textured(190)
        out, info = EnhancementSelector(edge_min_ratio=1e6).process(frame)  # imkânsız şart
        self.assertIs(out, frame)
        self.assertTrue(info["reverted"])
        self.assertEqual(info["method"], "yok")


class DegradeTests(unittest.TestCase):
    def test_fixed_intensity_is_used(self):
        img = textured(100)
        _, params = add_haze(img, np.random.default_rng(0), t=0.5, a=0.9)
        self.assertEqual((params["t"], params["A"]), (0.5, 0.9))
        _, params = add_low_light(img, np.random.default_rng(0), gamma=3.0)
        self.assertEqual(params["gamma"], 3.0)

    def test_default_random_stream_is_unchanged_by_fixed_gamma(self):
        # gama verilse de rng aynı sayıda çekim yapar: diğer parametreler değişmez.
        img = textured(100)
        _, free = add_low_light(img, np.random.default_rng(7))
        _, fixed = add_low_light(img, np.random.default_rng(7), gamma=3.0)
        self.assertEqual((free["photons"], free["sigma"]), (fixed["photons"], fixed["sigma"]))


if __name__ == "__main__":
    unittest.main()


class FogLevelTest(unittest.TestCase):
    """HUD için sis düzeyi: dark ölçütü eşiklere göre hafif / orta / yoğun."""

    def test_levels(self):
        from imgproc.analyze import fog_level
        self.assertEqual(fog_level(0.30), "hafif")
        self.assertEqual(fog_level(0.47), "orta")
        self.assertEqual(fog_level(0.60), "yoğun")
