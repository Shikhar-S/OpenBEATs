"""Audio loading. Reads a whole file or just a start/end part of it, mixes it down to
mono and resamples it to 16 kHz. Only the requested part is read from disk, so long
recordings are never loaded in full."""

from functools import lru_cache

import numpy as np

TARGET_SR = 16000
# Mean and standard deviation used to normalize the log-mel spectrogram. These are
# the AudioSet values that BEATs uses by default.
FBANK_MEAN, FBANK_STD = 15.41663, 6.55582

def fbank_stats(*confs) -> dict:
    """Return fbank_mean and fbank_std, taking each from the first config dict that
    sets it, or the default if none does."""
    out = {}
    for key, default in (("fbank_mean", FBANK_MEAN), ("fbank_std", FBANK_STD)):
        out[key] = float(next((c[key] for c in confs if c and c.get(key) is not None), default))
    return out

@lru_cache(maxsize=8)
def _resampler(orig_sr: int, target_sr: int):
    # Cached, because building a resampler computes its filter, which is slow to
    # redo for every clip.
    import torchaudio

    return torchaudio.transforms.Resample(orig_sr, target_sr)

def span(frames: int, sr: int, start=None, end=None):
    """Convert a start/end time in seconds to (first frame, number of frames),
    clipped to the length of the file."""
    s = 0 if start is None else max(0, int(round(start * sr)))
    e = frames if end is None else min(frames, int(round(end * sr)))
    return s, max(0, e - s)

def span_length(path, start=None, end=None, target_sr: int = TARGET_SR) -> int:
    """Length in samples, after resampling, of a file or part of it. Only the file
    header is read, not the audio."""
    import soundfile as sf

    info = sf.info(path)
    _, n = span(info.frames, info.samplerate, start, end)
    return int(round(n * target_sr / info.samplerate))

def load_audio(path, target_sr: int = TARGET_SR, *, start=None, end=None):
    """Load a file, or the part between start and end seconds, as mono float32 at
    target_sr. Returns (waveform, target_sr)."""
    import soundfile as sf

    with sf.SoundFile(path) as f:
        sr = f.samplerate
        s, n = span(f.frames, sr, start, end)
        f.seek(s)
        wav = f.read(n, dtype="float32", always_2d=False)
    if wav.ndim > 1:
        wav = wav.mean(axis=1)
    if sr != target_sr:
        import torch

        wav = _resampler(sr, target_sr)(torch.from_numpy(np.ascontiguousarray(wav))).numpy()
    return np.ascontiguousarray(wav, dtype=np.float32), target_sr
