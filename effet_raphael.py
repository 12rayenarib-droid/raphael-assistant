import subprocess
import tempfile
from pathlib import Path

FILTRE_RAPHAEL = (
    "highpass=f=150,"
    "equalizer=f=4500:t=q:w=1.5:g=5,"
    "chorus=0.7:0.9:20|35:0.25|0.2:0.25|0.3:1.0|1.5,"
    "aecho=0.8:0.85:50|110:0.25|0.12"
)


def appliquer_effet_bytes(wav_bytes: bytes) -> bytes:
    """Applique le filtre vocal Raphaël sur un audio WAV en mémoire via FFmpeg."""
    with tempfile.TemporaryDirectory() as tmp_dir:
        entree = Path(tmp_dir) / "brut.wav"
        sortie = Path(tmp_dir) / "effet.wav"
        entree.write_bytes(wav_bytes)
        commande = [
            "ffmpeg",
            "-y",
            "-loglevel", "error",
            "-i", str(entree),
            "-af", FILTRE_RAPHAEL,
            "-ar", "24000",
            "-ac", "1",
            str(sortie),
        ]
        subprocess.run(commande, check=True)
        return sortie.read_bytes()