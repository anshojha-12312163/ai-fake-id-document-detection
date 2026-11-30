import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
from PIL import Image
from fake_id_detector import extract_features, feature_names, synth_card


def test_feature_vector_is_52_long():
    img = Image.fromarray(np.random.randint(0, 255, (200, 320, 3), dtype=np.uint8))
    f = extract_features(img)
    assert f.shape == (52,) and len(feature_names()) == 52
    assert np.isfinite(f).all()


def test_synth_card_runs():
    rng = np.random.default_rng(0)
    assert synth_card(rng, fake=True).size == (320, 200)
