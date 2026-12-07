"""
Nighttime Low-Light Enhancement & Frame Clarity Scorer
- Applies LAB-space CLAHE to brighten dark vehicle silhouettes without distorting colors
- Penalizes extreme headlight bloom or pitch-black frames to feed the Two-Tier Night Certainty Gate
"""

from typing import Tuple
import cv2
import numpy as np


class NightVisionPreprocessor:
    def __init__(self, clip_limit: float = 2.6, tile_grid: Tuple[int, int] = (8, 8)):
        self.clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=tile_grid)

    def enhance(self, frame_bgr: np.ndarray) -> Tuple[np.ndarray, float]:
        lab = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2LAB)
        l_chan, a_chan, b_chan = cv2.split(lab)

        mean_luma = float(np.mean(l_chan))
        glare_ratio = float(np.mean(l_chan > 242))

        l_enhanced = self.clahe.apply(l_chan)
        enhanced_bgr = cv2.cvtColor(cv2.merge((l_enhanced, a_chan, b_chan)), cv2.COLOR_LAB2BGR)

        darkness_penalty = max(0.0, (55.0 - mean_luma) / 140.0) if mean_luma < 55.0 else 0.0
        glare_penalty = min(0.30, glare_ratio * 2.5)
        clarity_score = round(float(np.clip(1.0 - darkness_penalty - glare_penalty, 0.45, 1.0)), 3)
        return enhanced_bgr, clarity_score
