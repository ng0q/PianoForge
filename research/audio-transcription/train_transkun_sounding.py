"""Fine-tune Transkun V2 on sounding offsets, without a pedal output.

The pieces, microphones, split, and 20-epoch schedule match the key-off run.
Lumiere stays the validation piece. Psycho and the chromatic scale stay out.

Each note ends when the sound ends. partitura holds a key released under CC64
until the pedal lifts, and a repeated pitch cuts the previous sounding at the
new onset. Those pedal changes are not events in the target, and the model
queries only the 88 piano pitches.

The waves are the same microphone recordings. The sustain is already in the
recording, from the attack through the pedal release, so the file is the
sounding rather than a separate pedal track. Preparation resamples each take
to 44.1 kHz mono and keeps every sample that falls inside a sounding note.
Energy after the last sounding offset, where no target note remains, is faded
out. The interior of a note is left as recorded, including the sustain that
used to be attributed to a pedal event.
"""

from __future__ import annotations

import io
import json
import os
import pickle
import sys
import time
import zipfile
from math import gcd
from pathlib import Path

os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

REPO = Path(__file__).resolve().parent
sys.path.insert(0, str(REPO))

DATASET = Path("/Users/ilya/Documents/Samsung_project/data/dataset")
PREPARED = Path("/Users/ilya/Documents/Samsung_project/data/finetune/transkun-sounding")
THIRD_PARTY = Path("/Users/ilya/Documents/Samsung_project/data/amt-benchmark/third_party")
WEIGHTS = Path("/Users/ilya/Documents/Samsung_project/data/amt-benchmark/weights/transkun_v2.pt")
CONF = Path("/Users/ilya/Documents/Samsung_project/data/amt-benchmark/weights/transkun_v2.model.conf")
HISTORY_JSON = REPO / "results" / "transkun_sounding_001.json"
FIGURE_PNG = REPO / "results" / "transkun_sounding_001.png"
TRANSKUN_REPO = THIRD_PARTY / "Transkun"
sys.path.insert(0, str(TRANSKUN_REPO))

FS = 44100
VAL_PIECES = {"Lumiere"}
PIANO_PITCHES = list(range(21, 108 + 1))
# Damper and room tail after the last sounding offset. Inside a note the
# recording is kept, so the pedal sustain stays part of that note.
TAIL_S = 0.08
HOP_S = 8.0
CHUNK_S = 16.0
BATCH_SIZE = 1
LR = 1e-5
WEIGHT_DECAY = 1e-4
GRAD_CLIP = 1.0
LOSS_SCALE = 50.0
EPOCHS = 20
SEED = 20261130


def piece_name(folder_name: str) -> str:
    lowered = folder_name.lower()
    if "lumiere" in lowered:
        return "Lumiere"
    if "luma" in lowered:
        return "Luma"
    if "aot" in lowered:
        return "AoT"
    return folder_name


def device_name(folder_name: str) -> str:
    lowered = folder_name.lower()
    if "iphone" in lowered:
        return "iPhone"
    if "ipad" in lowered:
        return "iPad"
    return "piano"


def recorded_takes(dataset: Path):
    found = []
    for folder in sorted(path for path in dataset.rglob("*") if path.is_dir()):
        if "Tests" in folder.parts:
            continue
        wavs = sorted(
            path for path in folder.glob("*.wav") if not path.name.endswith(".clear.wav")
        )
        midis = sorted(path for path in folder.glob("*.mid") if path.name.count(".") == 1)
        if wavs and len(midis) == 1:
            found.append((folder, wavs, midis[0]))
    return found


def sounding_notes(midi_path: Path):
    """Piano notes whose offset is the end of the sounding. No pedal events."""
    from amt_benchmark.metrics import SUSTAIN_PEDAL_THRESHOLD, reference_notes_sustained
    from partitura.io.importmidi import load_performance_midi
    from transkun.Data import Note, validateNotes

    performance = load_performance_midi(str(midi_path), merge_tracks=True)
    notes = []
    for part in performance:
        part.sustain_pedal_threshold = SUSTAIN_PEDAL_THRESHOLD
        for note in part.notes:
            start = float(note["note_on"])
            end = float(note["sound_off"])
            pitch = int(note["midi_pitch"])
            velocity = int(note["velocity"])
            if end <= start:
                continue
            if pitch < 21 or pitch > 108:
                raise RuntimeError(f"{midi_path.name} has pitch {pitch} outside the piano")
            if not 0 <= velocity <= 127:
                raise RuntimeError(f"{midi_path.name} has velocity {velocity}")
            notes.append(Note(start, end, pitch, velocity, True, True))
    notes.sort(key=lambda note: (note.start, note.pitch, note.end))
    validateNotes(notes)
    reference = reference_notes_sustained(str(midi_path))
    stored = [(int(note.pitch), float(note.start), float(note.end)) for note in notes]
    if len(stored) != len(reference):
        raise RuntimeError(f"{midi_path.name} sounding notes do not match the benchmark reader")
    for got, expected in zip(stored, reference):
        if got[0] != expected[0] or abs(got[1] - expected[1]) > 1e-4 or abs(got[2] - expected[2]) > 1e-4:
            raise RuntimeError(f"{midi_path.name} sounding offset drifted from the benchmark reader")
    return notes


def read_mono(source: Path):
    import numpy as np
    import soundfile as sf
    from scipy.signal import resample_poly

    audio, rate = sf.read(source, always_2d=True)
    audio = audio.mean(axis=1)
    if rate != FS:
        divisor = gcd(int(rate), int(FS))
        audio = resample_poly(audio, int(FS) // divisor, int(rate) // divisor)
    return np.asarray(audio, dtype=np.float32), int(rate)


def fit_audio_to_sounding(audio, notes, sample_rate: int):
    """Keep the recorded note, including its pedal sustain, and fade the tail.

    From the start of the file through the last sounding offset the samples
    stay as recorded. That span already contains the sustain, so the offset
    is the end of the sound rather than a separate pedal controller. The room
    tail after the last offset has no target note, and it fades across TAIL_S.
    Rests inside the piece stay, including the phone noise.
    """
    import numpy as np

    if audio.size == 0:
        raise RuntimeError("recording is empty")
    last = 0
    for note in notes:
        end = int(round(note.end * sample_rate))
        last = max(last, min(audio.shape[0], max(0, end)))
    if last <= 0:
        raise RuntimeError("sounding notes do not overlap the recording")
    envelope = np.ones(audio.shape[0], dtype=np.float32)
    release = int(round(TAIL_S * sample_rate))
    fade_end = min(audio.shape[0], last + release)
    if fade_end > last:
        envelope[last:fade_end] = np.linspace(1.0, 0.0, fade_end - last, endpoint=False, dtype=np.float32)
    if fade_end < audio.shape[0]:
        envelope[fade_end:] = 0.0
    corrected = audio * envelope
    peak = float(np.max(np.abs(corrected))) if corrected.size else 0.0
    if peak > 1.0:
        corrected = corrected / peak
    return np.clip(corrected, -1.0, 1.0)


def write_model_wav(audio, destination: Path):
    import soundfile as sf

    destination.parent.mkdir(parents=True, exist_ok=True)
    sf.write(destination, audio, FS, subtype="PCM_16")
    info = sf.info(str(destination))
    return int(info.frames), float(info.duration)


def prepare_dataset():
    import soundfile as sf

    takes = recorded_takes(DATASET)
    if not takes:
        raise RuntimeError(f"no recordings under {DATASET}")
    rows = []
    samples = {"train": [], "val": []}
    used_names = set()
    extended = 0
    total_notes = 0
    for folder, wavs, midi_path in takes:
        notes = sounding_notes(midi_path)
        pedal_notes = [note for note in notes if note.pitch <= 0]
        if pedal_notes:
            raise RuntimeError(f"{midi_path.name} still contains a pedal event")
        from amt_benchmark.metrics import reference_notes

        key_release = {
            (pitch, round(start, 4)): end for pitch, start, end in reference_notes(str(midi_path))
        }
        for note in notes:
            total_notes += 1
            key_end = key_release.get((note.pitch, round(note.start, 4)))
            if key_end is not None and note.end > key_end + 0.05:
                extended += 1
        for wav_path in wavs:
            piece = piece_name(folder.name)
            device = device_name(folder.name)
            stem = f"{piece}__{device}"
            if stem in used_names:
                raise RuntimeError(f"two recordings would share the prepared name {stem}")
            used_names.add(stem)
            source_info = sf.info(str(wav_path))
            destination = PREPARED / "audio" / f"{stem}.wav"
            source_audio, _rate = read_mono(wav_path)
            corrected = fit_audio_to_sounding(source_audio, notes, FS)
            n_samples, duration_s = write_model_wav(corrected, destination)
            last_end = max(note.end for note in notes)
            if duration_s + 1e-3 < last_end:
                raise RuntimeError(f"{stem} ends at {duration_s:.3f}s before sounding offset {last_end:.3f}s")
            split = "val" if piece in VAL_PIECES else "train"
            relative = destination.relative_to(PREPARED).as_posix()
            samples[split].append(
                {
                    "audio_filename": relative,
                    "midi_filename": midi_path.name,
                    "duration": duration_s,
                    "notes": notes,
                    "fs": FS,
                    "nSamples": n_samples,
                    "nChannel": 1,
                }
            )
            rows.append(
                {
                    "piece": piece,
                    "device": device,
                    "split": split,
                    "duration_s": round(duration_s, 3),
                    "n_notes": len(notes),
                    "n_pedal_events": 0,
                    "last_sounding_s": round(last_end, 3),
                    "source_rate": int(source_info.samplerate),
                    "source_channels": int(source_info.channels),
                    "prepared_wav": str(destination),
                    "source_wav": str(wav_path),
                    "midi_path": str(midi_path),
                }
            )
    pieces = {row["piece"] for row in rows}
    missing = VAL_PIECES - pieces
    if missing:
        raise RuntimeError(f"validation pieces not in the dataset: {sorted(missing)}")
    if not samples["train"] or not samples["val"]:
        raise RuntimeError("the train or validation split is empty")
    PREPARED.mkdir(parents=True, exist_ok=True)
    for split, records in samples.items():
        with (PREPARED / f"{split}.pkl").open("wb") as handle:
            pickle.dump(records, handle)
    manifest_path = PREPARED / "manifest.json"
    manifest_path.write_text(json.dumps(rows, indent=2))
    print(
        f"{len(rows)} files, {total_notes} notes, {extended} extended past key release by more than 50 ms",
        flush=True,
    )
    return rows


def load_checkpoint(weights: Path, conf_path: Path):
    import torch

    if zipfile.is_zipfile(weights):
        with zipfile.ZipFile(weights) as bundle:
            conf_name = next(name for name in bundle.namelist() if name.endswith("model.conf"))
            weight_name = next(
                name
                for name in bundle.namelist()
                if name.endswith(".pt") and not name.endswith(".conf")
            )
            conf_path.write_bytes(bundle.read(conf_name))
            checkpoint = torch.load(
                io.BytesIO(bundle.read(weight_name)),
                map_location="cpu",
                weights_only=False,
            )
    else:
        checkpoint = torch.load(weights, map_location="cpu", weights_only=False)
    return checkpoint, conf_path


def load_model(device: str):
    import moduleconf
    import torch
    from transkun.ModelTransformer import TransKun

    checkpoint, conf_path = load_checkpoint(WEIGHTS, CONF)
    model_conf = moduleconf.parseFromFile(str(conf_path))["Model"].config
    model = TransKun(conf=model_conf)
    state = checkpoint["best_state_dict"] if "best_state_dict" in checkpoint else checkpoint["state_dict"]
    missing, unexpected = model.load_state_dict(state, strict=False)
    if len(missing) > 20:
        raise RuntimeError(
            f"checkpoint does not match Transkun "
            f"({len(missing)} missing keys, {len(unexpected)} unexpected keys)"
        )
    model.targetMIDIPitch = list(PIANO_PITCHES)
    for parameter in model.parameters():
        parameter.requires_grad = True
    model = model.to(device)
    total = sum(parameter.numel() for parameter in model.parameters())
    trainable = sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)
    print(
        f"trainable parameters {trainable / 1e6:.2f}M / {total / 1e6:.2f}M on {device}, "
        f"output pitches {len(model.targetMIDIPitch)} without pedal",
        flush=True,
    )
    return model


def interval_loss(model, batch, device: str):
    import torch

    audio = batch["audioSlices"].to(device)
    log_prob = model.log_prob(audio, batch["notes"])
    return -log_prob.sum(-1).mean()


def make_loader(dataset, seed: int, shuffle: bool):
    import torch
    from torch.utils.data import DataLoader
    from transkun.Data import DatasetMaestroIterator, collate_fn_batching

    iterator = DatasetMaestroIterator(
        dataset,
        hopSizeInSecond=HOP_S,
        chunkSizeInSecond=CHUNK_S,
        notesStrictlyContained=False,
        seed=seed,
    )
    return DataLoader(
        iterator,
        batch_size=BATCH_SIZE,
        shuffle=shuffle,
        num_workers=0,
        drop_last=False,
        collate_fn=collate_fn_batching,
    )


def mean_loss(model, dataset, seed: int, device: str) -> float:
    model.eval()
    loader = make_loader(dataset, seed, shuffle=False)
    total = 0.0
    count = 0
    import torch

    for batch in loader:
        with torch.no_grad():
            total += float(interval_loss(model, batch, device))
        count += 1
    if count == 0:
        raise RuntimeError("a split produced no 16 s chunks")
    return total / count


def read_model_wav(path: str):
    import numpy as np
    import soundfile as sf
    import torch

    audio, rate = sf.read(path, always_2d=True)
    if rate != FS:
        raise RuntimeError(f"{path} is {rate} Hz, expected {FS}")
    return torch.from_numpy(np.ascontiguousarray(audio, dtype=np.float32))


def predicted_notes(model, wav_path: str, device: str):
    waveform = read_model_wav(wav_path).to(device)
    import torch

    with torch.no_grad():
        estimated = model.transcribe(waveform)
    notes = []
    pedal = 0
    for note in estimated:
        if note.pitch <= 0:
            pedal += 1
            continue
        notes.append((int(note.pitch), float(note.start), float(note.end)))
    if pedal:
        raise RuntimeError(f"{wav_path} produced {pedal} pedal events")
    return notes


def split_accuracy(model, rows, device: str):
    import numpy as np
    from amt_benchmark.metrics import reference_notes, reference_notes_sustained, score_pair

    onset_f1 = []
    sounding_f1 = []
    key_f1 = []
    model.eval()
    for row in rows:
        estimated = predicted_notes(model, row["prepared_wav"], device)
        sounding = reference_notes_sustained(row["midi_path"])
        key_release = reference_notes(row["midi_path"])
        onset_f1.append(score_pair(sounding, estimated)["onset"]["f1"])
        sounding_f1.append(score_pair(sounding, estimated)["onset_offset"]["f1"])
        key_f1.append(score_pair(key_release, estimated)["onset_offset"]["f1"])
    return float(np.mean(onset_f1)), float(np.mean(sounding_f1)), float(np.mean(key_f1))


def save_weights(model, path: Path, epoch: int, metrics: dict):
    import torch

    path.parent.mkdir(parents=True, exist_ok=True)
    state = {key: value.detach().cpu() for key, value in model.state_dict().items()}
    torch.save(
        {
            "epoch": epoch,
            "state_dict": state,
            "metrics": metrics,
            "target_midi_pitch": list(PIANO_PITCHES),
            "pedal_output": False,
            "offset": "sounding end; CC64 extends note-off until pedal release, no pedal event",
        },
        path,
    )


def fit(model, epochs: int, device: str):
    import numpy as np
    import torch
    from transkun.Data import DatasetMaestro

    train_ds = DatasetMaestro(str(PREPARED), str(PREPARED / "train.pkl"))
    val_ds = DatasetMaestro(str(PREPARED), str(PREPARED / "val.pkl"))
    manifest = json.loads((PREPARED / "manifest.json").read_text())
    train_rows = [row for row in manifest if row["split"] == "train"]
    val_rows = [row for row in manifest if row["split"] == "val"]
    optimizer = torch.optim.AdamW(
        (parameter for parameter in model.parameters() if parameter.requires_grad),
        lr=LR,
        weight_decay=WEIGHT_DECAY,
    )
    history = []
    best_f1 = -1.0
    for epoch in range(1, epochs + 1):
        started = time.perf_counter()
        model.train()
        loader = make_loader(train_ds, SEED + epoch, shuffle=True)
        losses = []
        grad_norms = []
        n_steps = len(loader)
        for step, batch in enumerate(loader, start=1):
            optimizer.zero_grad(set_to_none=True)
            loss = interval_loss(model, batch, device)
            if not torch.isfinite(loss):
                raise RuntimeError(f"non-finite loss at epoch {epoch} step {step}")
            (loss / LOSS_SCALE).backward()
            grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP)
            optimizer.step()
            if device == "mps":
                torch.mps.synchronize()
            loss_value = float(loss.detach())
            losses.append(loss_value)
            grad_norms.append(float(grad_norm))
            if step == 1 or step % 20 == 0 or step == n_steps:
                print(
                    f"  epoch {epoch} step {step}/{n_steps} loss {loss_value:.1f}",
                    flush=True,
                )
        model.eval()
        val_loss = mean_loss(model, val_ds, SEED, device)
        train_onset, train_sounding, train_key = split_accuracy(model, train_rows, device)
        val_onset, val_sounding, val_key = split_accuracy(model, val_rows, device)
        row = {
            "epoch": epoch,
            "train_loss": float(np.mean(losses)),
            "val_loss": float(val_loss),
            "train_onset_f1": train_onset,
            "val_onset_f1": val_onset,
            "train_sounding_f1": train_sounding,
            "val_sounding_f1": val_sounding,
            "train_key_release_f1": train_key,
            "val_key_release_f1": val_key,
            "grad_norm": float(np.mean(grad_norms)),
            "seconds": round(time.perf_counter() - started, 1),
        }
        history.append(row)
        HISTORY_JSON.parent.mkdir(parents=True, exist_ok=True)
        HISTORY_JSON.write_text(json.dumps(history, indent=2))
        save_weights(model, PREPARED / "last.pt", epoch, row)
        if row["val_sounding_f1"] > best_f1:
            best_f1 = row["val_sounding_f1"]
            save_weights(model, PREPARED / "best.pt", epoch, row)
        print(
            f"epoch {epoch:02d}  train loss {row['train_loss']:.1f}  val loss {row['val_loss']:.1f}  "
            f"train onset F1 {row['train_onset_f1']:.3f}  val onset F1 {row['val_onset_f1']:.3f}  "
            f"val sounding F1 {row['val_sounding_f1']:.3f}  val key-release F1 {row['val_key_release_f1']:.3f}  "
            f"{row['seconds']:.0f}s",
            flush=True,
        )
    return history


def save_figure(history):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    epochs = [row["epoch"] for row in history]
    figure, axes = plt.subplots(1, 2, figsize=(10, 3.5))
    axes[0].plot(epochs, [row["train_loss"] for row in history], marker="o", label="train")
    axes[0].plot(epochs, [row["val_loss"] for row in history], marker="o", label="val")
    axes[0].set_xlabel("epoch")
    axes[0].set_ylabel("loss")
    axes[0].set_title("Interval loss")
    axes[0].legend()
    axes[1].plot(epochs, [row["train_onset_f1"] for row in history], marker="o", label="train onset")
    axes[1].plot(epochs, [row["val_onset_f1"] for row in history], marker="o", label="val onset")
    axes[1].plot(
        epochs,
        [row["val_sounding_f1"] for row in history],
        marker="o",
        label="val sounding offset",
    )
    axes[1].plot(
        epochs,
        [row["val_key_release_f1"] for row in history],
        marker="o",
        label="val key release",
    )
    axes[1].set_xlabel("epoch")
    axes[1].set_ylabel("F1")
    axes[1].set_ylim(0, 1)
    axes[1].set_title("Onset and offset F1")
    axes[1].legend()
    figure.tight_layout()
    FIGURE_PNG.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(FIGURE_PNG, dpi=120)
    plt.close(figure)


def main():
    import torch

    prepare_dataset()
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    model = load_model(device)
    history = fit(model, EPOCHS, device)
    save_figure(history)
    print(f"wrote {HISTORY_JSON}", flush=True)
    return history


if __name__ == "__main__":
    main()
