"""Verify the fixed 2 GB MAESTRO training addition without launching training."""

import hashlib
import json
import math
import zlib
from collections import Counter
from pathlib import Path

from piano_ml.data import MaestroWindows, load_records
from piano_ml.midi import read_performance


def main():
    root = Path("data/maestro")
    diagnostics = Path("diagnostics")
    before = json.loads((diagnostics / "training-data-before-2026-10-25.json").read_text(encoding="utf-8"))
    planned = json.loads((diagnostics / "additional-download-plan-2026-10-25.json").read_text(encoding="utf-8"))
    completed = json.loads((root / "additional-download-plan.json").read_text(encoding="utf-8"))
    assert completed["status"] == "complete", "Download has not completed."
    assert completed["records"] == planned["records"], "The downloaded selection differs from the fixed plan."
    assert completed["downloaded_additional_bytes"] == planned["planned_additional_bytes"]
    files = [file for record in planned["records"] for file in record["files"]]
    verified = []
    for file in files:
        path = root / file["path"]
        assert path.stat().st_size == file["bytes"], str(path)
        checksum = 0
        with path.open("rb") as stream:
            for block in iter(lambda: stream.read(1024 * 1024), b""):
                checksum = zlib.crc32(block, checksum)
        assert f"{checksum & 0xffffffff:08x}" == file["crc32"], str(path)
        verified.append(file["path"])
    after = {split: load_records(root, split) for split in ("train", "validation", "test")}
    existing = set(before["existing_files"])
    assert not existing.intersection(verified)
    assert all((root / name).stat().st_size == size for name, size in before["existing_files"].items())
    hashes = {name: hashlib.sha256((root / name).read_bytes()).hexdigest() for name in before["sha256"]}
    assert hashes == before["sha256"]
    assert all(after[split] == before["records"][split] for split in ("validation", "test"))
    old_train = {row["audio_filename"] for row in before["records"]["train"]}
    new_audio = {file["path"] for file in files if file["kind"] == "audio"}
    assert {row["audio_filename"] for row in after["train"]} == old_train | new_audio
    assert all(record["split"] == "train" for record in planned["records"])
    targets = MaestroWindows(root, "train", seconds=4, windows_per_file=1,
                            multi_target=True, note_duration="sustain_extended", pedal_events=True,
                            event_target_mode="triangular", hop_length=320)
    pitch_counts = Counter()
    note_events = pedal_intervals = pairs_checked = 0
    for index, row in enumerate(targets.records):
        if row["audio_filename"] not in new_audio:
            continue
        waveform, labels = targets[index]
        assert len(waveform) == 64000
        for head, values in labels.items():
            if head != "reference_notes":
                assert values.shape == (201, 1 if head.startswith("pedal") else 88)
        notes, pedals = read_performance(root / row["midi_filename"])
        note_events += len(notes)
        pedal_intervals += len(pedals)
        pitch_counts.update(note.pitch for note in notes)
        pairs_checked += 1
    assert pairs_checked == len(planned["records"])
    active_bytes = {split: sum((root / row[field]).stat().st_size
                              for row in rows for field in ("audio_filename", "midi_filename"))
                    for split, rows in after.items()}
    train_count = len(after["train"])
    windows = train_count * 32
    report = {"source": planned["source"], "version": planned["version"], "date": "2026-10-25",
              "status": "verified", "mode": "append official training pairs; no pitch focus",
              "requested_additional_bytes": 2000000000,
              "added_bytes": completed["downloaded_additional_bytes"],
              "estimated_compressed_transfer_bytes": planned["estimated_transfer_bytes"],
              "seed": planned["seed"], "new_train_recordings": len(new_audio),
              "new_audio_hours": sum(record["seconds"] for record in planned["records"]) / 3600,
              "before_counts": before["counts"], "after_counts": {split: len(rows) for split, rows in after.items()},
              "before_hours": before["hours"],
              "after_hours": {split: sum(float(row["duration"]) for row in rows) / 3600 for split, rows in after.items()},
              "active_pair_bytes_after": active_bytes,
              "verified_crc32_files": len(verified), "new_pairs_four_second_seven_head_targets": pairs_checked,
              "all_new_pairs_in_training_loader": True, "metadata_unchanged": True,
              "exclusions_unchanged": True, "old_file_sizes_unchanged": True,
              "validation_and_test_records_unchanged": True, "sha256": hashes,
              "new_note_events": note_events, "new_pedal_intervals": pedal_intervals,
              "new_pitch_counts": dict(sorted(pitch_counts.items())),
              "training": {"windows_per_file": 32, "training_recordings": train_count,
                           "windows_per_epoch": windows, "seconds_per_window": 4,
                           "sampled_audio_hours_per_epoch_with_overlap": windows * 4 / 3600,
                           "physical_batch_size": 6, "accumulation_steps": 2,
                           "microbatches_per_epoch": math.ceil(windows / 6),
                           "optimizer_updates_per_epoch": math.ceil(math.ceil(windows / 6) / 2)},
              "long_training_launched": False}
    (diagnostics / "training-data-addition-2026-10-25.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8")
    (diagnostics / "additional-download-plan-2026-10-25.json").write_text(
        json.dumps(completed, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({key: report[key] for key in ("added_bytes", "new_train_recordings", "new_audio_hours",
                                                 "after_counts", "after_hours", "verified_crc32_files", "training")}, indent=2))


if __name__ == "__main__":
    main()
