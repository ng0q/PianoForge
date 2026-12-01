"""Render a recorded instrument MIDI file to a dry piano wave.

The wave is the SoundFont performance of that file: note-on, note-off,
velocity, and CC64. FluidSynth holds a key released under the sustain pedal
until the pedal comes up, and a repeated pitch cuts the previous sounding.
Time zero of the wave is time zero of the MIDI, so the silence before the
first attack stays in place and lines up with `reference_notes_sustained`.

Chorus and reverb stay off. The samples are a close-miked Yamaha C5, and the
room and the phone microphone are not part of the render. Each file is
48 kHz, 16-bit PCM, with the peak scaled to about -1 dB. The name is the
MIDI stem plus `.clear.wav`, in the same folder as the MIDI.
"""

from __future__ import annotations

import shutil
import subprocess
import tarfile
import tempfile
from pathlib import Path

import numpy as np
import pretty_midi
import soundfile as sf

from amt_benchmark.orchestrate import download

SAMPLE_RATE = 48000
TAIL_S = 4.0
PEAK = 0.89
CLEAR_SUFFIX = ".clear.wav"

SOUNDFONT_URL = (
    "https://freepats.zenvoid.org/Piano/SalamanderGrandPiano/"
    "SalamanderGrandPiano-SF2-V3+20200602.tar.xz"
)
SOUNDFONT_ARCHIVE = "SalamanderGrandPiano-SF2-V3+20200602.tar.xz"

_FLUIDSYNTH_CANDIDATES = (
    "/opt/homebrew/bin/fluidsynth",
    "/opt/homebrew/opt/fluid-synth/bin/fluidsynth",
    "/usr/local/bin/fluidsynth",
)


def is_instrument_midi(path: Path) -> bool:
    """A reference MIDI has one suffix. `take.hft.mid` is a model export."""
    return path.suffix.lower() == ".mid" and path.name.count(".") == 1


def is_clear_wav(path: Path) -> bool:
    return path.name.endswith(CLEAR_SUFFIX)


def clear_wav_path(midi_path: Path) -> Path:
    return midi_path.with_name(f"{midi_path.stem}{CLEAR_SUFFIX}")


def instrument_midis(dataset: Path) -> list[Path]:
    """One instrument MIDI from each folder that has exactly one.

    Folders are ordered Psycho, then the chromatic scale, then the rest by name.
    """
    found = []
    for folder in dataset.rglob("*"):
        if not folder.is_dir():
            continue
        midis = sorted(path for path in folder.glob("*.mid") if is_instrument_midi(path))
        if len(midis) == 1:
            found.append(midis[0])

    def sort_key(path: Path):
        name = path.parent.name.lower()
        rank = {"psycho": 0, "chromatic-gamma": 1}.get(name, 2)
        return (rank, name)

    return [path for path in sorted(found, key=sort_key)]


def fluidsynth_binary() -> str:
    found = shutil.which("fluidsynth")
    if found:
        return found
    for candidate in _FLUIDSYNTH_CANDIDATES:
        if Path(candidate).is_file():
            return candidate
    raise FileNotFoundError(
        "fluidsynth is not installed. The render needs the FluidSynth 2 binary."
    )


def ensure_soundfont(directory: Path) -> Path:
    """Return the Salamander Yamaha C5 SoundFont, downloading it if needed.

    Alexander Holm recorded the piano. The FreePats project packaged this SF2.
    The license is CC BY 3.0.
    """
    directory.mkdir(parents=True, exist_ok=True)
    present = [path for path in directory.rglob("*.sf2") if path.stat().st_size > 1_000_000]
    if present:
        return max(present, key=lambda path: path.stat().st_size)
    archive = directory / SOUNDFONT_ARCHIVE
    download(SOUNDFONT_URL, archive)
    with tarfile.open(archive) as bundle:
        members = [member for member in bundle.getmembers() if member.name.endswith(".sf2")]
        if len(members) != 1:
            raise RuntimeError(f"{archive.name} does not contain one SoundFont")
        member = members[0]
        member.name = Path(member.name).name
        bundle.extract(member, directory, filter="data")
    extracted = directory / member.name
    if extracted.stat().st_size < 1_000_000:
        raise RuntimeError(f"extracted SoundFont is too small: {extracted}")
    return extracted


def render_midi(
    midi_path: Path,
    destination: Path,
    *,
    soundfont: Path,
    sample_rate: int = SAMPLE_RATE,
) -> Path:
    """Render one MIDI file and write `destination` as 16-bit PCM."""
    midi_path = Path(midi_path)
    destination = Path(destination)
    soundfont = Path(soundfont)
    if not midi_path.is_file():
        raise FileNotFoundError(midi_path)
    if not soundfont.is_file():
        raise FileNotFoundError(soundfont)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as temporary:
        folder = Path(temporary)
        tailed = folder / "tailed.mid"
        raw = folder / "render.wav"
        _write_tailed_midi(midi_path, tailed)
        _run_fluidsynth(tailed, raw, soundfont=soundfont, sample_rate=sample_rate)
        _write_normalized(raw, destination, sample_rate)
    return destination


def render_dataset(
    dataset: Path,
    soundfont: Path,
    *,
    sample_rate: int = SAMPLE_RATE,
    overwrite: bool = False,
) -> list[Path]:
    """Render every instrument MIDI under `dataset` to `*.clear.wav`."""
    written = []
    for midi_path in instrument_midis(dataset):
        destination = clear_wav_path(midi_path)
        if destination.exists() and not overwrite and _render_complete(destination, midi_path):
            written.append(destination)
            continue
        render_midi(midi_path, destination, soundfont=soundfont, sample_rate=sample_rate)
        written.append(destination)
    return written


def _write_tailed_midi(midi_path: Path, destination: Path) -> None:
    midi = pretty_midi.PrettyMIDI(str(midi_path))
    end = float(midi.get_end_time())
    if end <= 0:
        raise ValueError(f"{midi_path} has no timeline")
    # A later pan event keeps the player running so the last notes can decay.
    # Pan at center does not move a mono piano and does not clear the pedal.
    for instrument in midi.instruments:
        if instrument.is_drum:
            continue
        instrument.control_changes.append(
            pretty_midi.ControlChange(number=10, value=64, time=end + TAIL_S)
        )
    midi.write(str(destination))


def _run_fluidsynth(midi_path: Path, destination: Path, *, soundfont: Path, sample_rate: int) -> None:
    command = [
        fluidsynth_binary(),
        "-niq",
        "-R",
        "0",
        "-C",
        "0",
        "-g",
        "0.5",
        "-r",
        str(sample_rate),
        "-T",
        "wav",
        "-O",
        "float",
        "-F",
        str(destination),
        str(soundfont),
        str(midi_path),
    ]
    completed = subprocess.run(command, check=False, capture_output=True, text=True)
    if completed.returncode != 0 or not destination.is_file():
        detail = (completed.stderr or completed.stdout or "").strip()
        raise RuntimeError(f"fluidsynth exited {completed.returncode}: {detail[-2000:]}")


def _write_normalized(source: Path, destination: Path, sample_rate: int) -> None:
    audio, rate = sf.read(str(source), always_2d=True)
    if int(rate) != int(sample_rate):
        raise RuntimeError(f"render sample rate is {rate}, expected {sample_rate}")
    peak = float(np.max(np.abs(audio))) if audio.size else 0.0
    if peak <= 1e-8:
        raise RuntimeError(f"render of {source} is silent")
    audio = audio * (PEAK / peak)
    if audio.shape[1] == 1:
        audio = audio[:, 0]
    sf.write(str(destination), audio, sample_rate, subtype="PCM_16")


def _render_complete(wav_path: Path, midi_path: Path) -> bool:
    if wav_path.stat().st_size < 10_000:
        return False
    try:
        duration = float(sf.info(str(wav_path)).duration)
        end = float(pretty_midi.PrettyMIDI(str(midi_path)).get_end_time())
    except Exception:
        return False
    return duration + 0.05 >= end


def _rms(audio: np.ndarray, rate: int, start: float, end: float) -> float:
    segment = audio[int(start * rate) : int(end * rate)]
    if segment.size == 0:
        return 0.0
    return float(np.sqrt(np.mean(np.square(segment))))


def self_check() -> dict:
    """A leading rest stays silent, and a pedal-held note outlasts the key release.

    The check uses the small GM piano shipped with pretty_midi. C4 starts at
    1.0 s. G4 is released at 0.45 s and the pedal holds it until 1.6 s.
    """
    font = Path(pretty_midi.__file__).resolve().parent / "TimGM6mb.sf2"
    if not font.is_file():
        raise FileNotFoundError(font)
    with tempfile.TemporaryDirectory() as temporary:
        folder = Path(temporary)
        midi_path = folder / "probe.mid"
        wav_path = folder / "probe.clear.wav"
        midi = pretty_midi.PrettyMIDI()
        instrument = pretty_midi.Instrument(program=0, name="Piano")
        instrument.notes.append(pretty_midi.Note(velocity=100, pitch=60, start=1.0, end=1.2))
        instrument.notes.append(pretty_midi.Note(velocity=100, pitch=67, start=0.3, end=0.45))
        instrument.control_changes.extend(
            [
                pretty_midi.ControlChange(number=64, value=127, time=0.0),
                pretty_midi.ControlChange(number=64, value=0, time=1.6),
            ]
        )
        midi.instruments.append(instrument)
        midi.write(str(midi_path))
        assert clear_wav_path(midi_path) == wav_path
        render_midi(midi_path, wav_path, soundfont=font, sample_rate=SAMPLE_RATE)
        audio, rate = sf.read(str(wav_path), always_2d=False)
        duration = len(audio) / rate
    rest = _rms(audio, rate, 0.05, 0.20)
    held = _rms(audio, rate, 0.70, 0.90)
    attack = _rms(audio, rate, 1.05, 1.15)
    released = _rms(audio, rate, 1.85, 2.05)
    assert duration > 1.6, duration
    assert attack > rest * 5, (attack, rest)
    assert held > released * 5, (held, released)
    named = clear_wav_path(Path("take-20261125-172521.mid"))
    assert named.name == "take-20261125-172521.clear.wav"
    return {
        "passed": True,
        "case": "dry_piano_rest_and_pedal",
        "duration_s": duration,
        "rest_rms": rest,
        "pedal_held_rms": held,
        "after_pedal_rms": released,
    }
