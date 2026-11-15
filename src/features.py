"""Audio loading, segmentation and feature extraction."""
import numpy as np
import librosa
from scipy.fftpack import dct

SR = 16000          # sample rate (Hz)
SEG_SECONDS = 4     # segment length
N_FFT = 512
HOP = 160


def load_audio(path, sr=SR):
    """Load an audio file as mono at 16 kHz and normalize the amplitude."""
    y, _ = librosa.load(path, sr=sr, mono=True)
    peak = np.max(np.abs(y)) if len(y) else 0
    return y / peak if peak > 0 else y


def split_segments(y, sr=SR, seg_seconds=SEG_SECONDS):
    """Split audio into fixed-length segments; pad the last one if needed.
    Very short leftovers (< 1 s) are dropped unless it is the only segment."""
    seg_len = sr * seg_seconds
    segments = []
    for start in range(0, len(y), seg_len):
        seg = y[start:start + seg_len]
        if len(seg) < sr and segments:
            continue
        if len(seg) < seg_len:
            seg = np.pad(seg, (0, seg_len - len(seg)))
        segments.append(seg)
    return segments


def _linear_filterbank(sr, n_fft, n_filters=20):
    """Triangular filters spaced linearly in frequency (used for LFCC)."""
    freqs = np.linspace(0, sr / 2, n_fft // 2 + 1)
    edges = np.linspace(0, sr / 2, n_filters + 2)
    fb = np.zeros((n_filters, len(freqs)))
    for i in range(n_filters):
        lo, mid, hi = edges[i], edges[i + 1], edges[i + 2]
        up = (freqs - lo) / (mid - lo)
        down = (hi - freqs) / (hi - mid)
        fb[i] = np.maximum(0, np.minimum(up, down))
    return fb


def lfcc(y, sr=SR, n_lfcc=20):
    power = np.abs(librosa.stft(y, n_fft=N_FFT, hop_length=HOP)) ** 2
    fb = _linear_filterbank(sr, N_FFT, n_filters=n_lfcc)
    log_energy = np.log(fb @ power + 1e-10)
    return dct(log_energy, type=2, axis=0, norm="ortho")[:n_lfcc]


def extract_features(seg, sr=SR):
    """Return one fixed-length feature vector for a segment."""
    mfcc = librosa.feature.mfcc(y=seg, sr=sr, n_mfcc=20, n_fft=N_FFT, hop_length=HOP)
    lf = lfcc(seg, sr)
    centroid = librosa.feature.spectral_centroid(y=seg, sr=sr, n_fft=N_FFT, hop_length=HOP)
    bandwidth = librosa.feature.spectral_bandwidth(y=seg, sr=sr, n_fft=N_FFT, hop_length=HOP)
    rolloff = librosa.feature.spectral_rolloff(y=seg, sr=sr, n_fft=N_FFT, hop_length=HOP)
    zcr = librosa.feature.zero_crossing_rate(seg, hop_length=HOP)
    blocks = [mfcc, lf, centroid, bandwidth, rolloff, zcr]
    return np.concatenate([np.r_[b.mean(axis=1), b.std(axis=1)] for b in blocks])


def file_to_features(path):
    y = load_audio(path)
    return np.array([extract_features(s) for s in split_segments(y)])
