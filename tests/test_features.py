import numpy as np
from src.features import SR, SEG_SECONDS, extract_features, split_segments


def test_split_pads_and_counts():
    y = np.random.randn(SR * 9).astype(np.float32)
    segs = split_segments(y)
    assert len(segs) == 3
    assert all(len(s) == SR * SEG_SECONDS for s in segs)


def test_feature_vector_is_fixed_length():
    a = extract_features(np.random.randn(SR * SEG_SECONDS).astype(np.float32))
    b = extract_features(np.random.randn(SR * SEG_SECONDS).astype(np.float32))
    assert a.shape == b.shape
