"""Audio -> one 768-dim vector per track, using MAEST.

Kept separate from musicmap.py so the CLI does not pay the torch import unless it
is actually going to embed something.
"""
import functools, subprocess
from pathlib import Path

import numpy as np

print = functools.partial(print, flush=True)  # progress must show through a pipe

MODEL = "mtg-upf/discogs-maest-30s-pw-129e"
MODEL_REV = "e5d670316c61b18aaef46ce66242fcd73870d792"
SR = 16000
WIN = 30 * SR
NWIN = 3      # windows per track
AUDIO = {".mp3", ".flac", ".wav", ".m4a", ".aiff", ".aif", ".ogg", ".opus", ".wma"}


def find_audio(roots):
    return sorted({p for r in roots for p in Path(r).rglob("*")
                   if p.is_file() and p.suffix.lower() in AUDIO})


def decode(path, start=None):
    """-> mono 16k float32, or None if ffmpeg can't read it.

    `start` is an input seek, so it does not decode the whole file to reach it."""
    seek = ["-ss", f"{start:.2f}", "-t", "30"] if start is not None else []
    p = subprocess.run(
        ["ffmpeg", "-v", "error", *seek[:2], "-i", str(path), *seek[2:],
         "-f", "f32le", "-ac", "1", "-ar", str(SR), "-"], capture_output=True)
    if p.returncode or len(p.stdout) < WIN // 4:
        return None
    return np.frombuffer(p.stdout, dtype=np.float32)


def duration(path):
    """Seconds from the container header. 0 if unreadable."""
    try:
        import mutagen
        return mutagen.File(path).info.length
    except Exception:
        return 0


def windows(y, n=NWIN):
    """n 30s windows spread over the track, skipping intro and outro."""
    if len(y) <= WIN:
        return np.stack([np.pad(y, (0, WIN - len(y)))] * n)
    starts = (np.linspace(0.15, 0.85, n) * (len(y) - WIN)).astype(int)
    return np.stack([y[s:s + WIN] for s in starts])


def load(p):
    """Runs in a decoder thread. -> (path, seconds, windows|None)

    Seeks to each window instead of decoding the whole track: 90s of audio touched
    per track rather than the full five minutes. Falls back to a full decode when
    the header has no usable duration."""
    dur = duration(p)
    if dur < 35:
        y = decode(p)
        return (p, 0, None) if y is None else (p, round(len(y) / SR, 1), windows(y))
    segs = [decode(p, s) for s in np.linspace(0.15, 0.85, NWIN) * (dur - 30)]
    if any(s is None for s in segs):
        return (p, 0, None)
    return (p, round(dur, 1),
            np.stack([np.pad(s, (0, max(0, WIN - len(s))))[:WIN] for s in segs]))


class Maest:
    """The model. ~500MB, downloaded once into the HuggingFace cache."""

    def __init__(self):
        import torch
        from transformers import AutoFeatureExtractor, AutoModelForAudioClassification
        self.torch = torch
        print(f"loading {MODEL} ...")
        self.fe = AutoFeatureExtractor.from_pretrained(
            MODEL, revision=MODEL_REV, trust_remote_code=True)
        self.m = AutoModelForAudioClassification.from_pretrained(
            MODEL, revision=MODEL_REV, trust_remote_code=True).eval()
        self.dev = "cuda" if torch.cuda.is_available() else "cpu"
        self.m.to(self.dev)
        self.labels = self.m.config.id2label
        print(f"running on {self.dev}"
              + ("" if self.dev == "cuda" else "  (no NVIDIA GPU found, this will be slow)"))

    def embed(self, tracks):
        """tracks: list of (w, 480000) window stacks
        -> [(vec768 L2-normed, [(label, prob) x5])]"""
        torch = self.torch
        with torch.no_grad():
            x = self.fe([w for t in tracks for w in t], sampling_rate=SR,
                        return_tensors="pt")
            with torch.autocast("cuda", torch.float16, enabled=self.dev == "cuda"):
                o = self.m(**{k: v.to(self.dev) for k, v in x.items()},
                           output_hidden_states=True)
            n = len(tracks)
            v = o.hidden_states[-1][:, 0].float().reshape(n, -1, 768).mean(1).cpu().numpy()
            p = o.logits.float().softmax(-1).reshape(n, -1, 400).mean(1).cpu().numpy()
        return [(v[i] / (np.linalg.norm(v[i]) + 1e-9),
                 [(self.labels[int(j)], round(float(p[i][j]), 3))
                  for j in p[i].argsort()[::-1][:5]])
                for i in range(n)]


def selftest(root):
    """Two windows of one track must look more alike than windows of two tracks.
    If this fails the embeddings are noise and nothing downstream means anything."""
    files = find_audio([root])[:40]
    assert len(files) >= 2, f"need 2+ audio files under {root}"
    rng = np.random.default_rng(0)
    a, b = (files[i] for i in rng.choice(len(files), 2, replace=False))
    net = Maest()
    def one(f):
        y = decode(f)
        assert y is not None, f"could not decode {f.name}"
        return [v for v, _ in net.embed([w[None] for w in windows(y)])]
    va, vb = one(a), one(b)
    intra = np.mean([va[0] @ va[1], va[0] @ va[2], vb[0] @ vb[1], vb[0] @ vb[2]])
    inter = np.mean([x @ y for x in va for y in vb])
    print(f"same track {intra:.3f}   different tracks {inter:.3f}\n  {a.name}\n  {b.name}")
    assert intra > inter + 0.02, "embeddings do not separate tracks"
    print("selftest OK")
