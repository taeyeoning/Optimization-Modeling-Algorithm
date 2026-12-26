"""Scenario manifest shared by generation, training and held-out evaluation."""
from dataclasses import dataclass
import json
from pathlib import Path


FORMAT = "event_replan_eta_dataset_v1"
SPLITS = ("train", "validation", "test", "stress")


def load(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


@dataclass(frozen=True)
class Dataset:
    path: Path
    splits: dict

    @classmethod
    def read(cls, path, data):
        path = Path(path).resolve()
        splits = data["splits"]
        if set(splits) != set(SPLITS) or not splits["train"]:
            raise ValueError("ETA manifest needs a nonempty train split and validation, test and stress lists")
        ids, files = set(), set()
        for entries in splits.values():
            if not isinstance(entries, list):
                raise ValueError("Each manifest split must be a list of scenarios")
            for entry in entries:
                filename = Path(entry["path"])
                resolved = (path.parent / filename).resolve()
                if filename.is_absolute() or not resolved.is_relative_to(path.parent):
                    raise ValueError(f"Manifest case is outside the dataset: {filename}")
                if entry["id"] in ids or resolved in files:
                    raise ValueError(f"Duplicate scenario in dataset: {entry['id']}")
                ids.add(entry["id"])
                files.add(resolved)
        return cls(path, splits)

    def scenario(self, entry):
        data = load(self.path.parent / entry["path"])
        if data.get("scenario_id") != entry["id"]:
            raise ValueError(f"Manifest scenario ID mismatch: {entry['path']}")
        return data


def load_input(path):
    path = Path(path)
    if path.is_dir():
        path = path / "manifest.json"
    data = load(path)
    return Dataset.read(path, data) if data.get("format") == FORMAT else data
