"""Generate reproducible ETA revision cases and verify them with the event controller."""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from contextlib import nullcontext
from dataclasses import asdict, replace
import json
import math
import os
from pathlib import Path
import random
import statistics
import tempfile

from harbor_common.domain import EPS, Assignment, Config, Terminal, fits, overlaps, qc_overloads, spatial_length
from paper_baseline.settings import PaperSettings
from .config import Experiment
from .controller import Controller
from .data import Snapshot, vessel
from .dataset import FORMAT, SPLITS


TERMINALS = {"A": Terminal("A", 1500, 14, 16), "B": Terminal("B", 2800, 17, 29)}
SETTINGS = PaperSettings()
PHYSICAL = Config(horizon=SETTINGS.horizon, max_wait=SETTINGS.horizon, safety_ratio=0.05, hard_etd=True)
TRANSFERS = {"A": {"B": 2.0}, "B": {"A": 2.0}}
DEFAULT_COUNTS = dict(train=1200, validation=240, test=240, stress=80)
# Mean and standard deviation of the initial ATA - ETA error, and the
# standard deviation of the new forecast error at a 24 h lead.
ERRORS = {"routine": (0.35, 3.0, 1.25), "volatile": (1.25, 6.4, 2.75), "disruption": (4.0, 9.0, 4.2)}
SOURCES = [
    "https://www.mdpi.com/2077-1312/11/12/2240",
    "https://www.mdpi.com/2071-1050/15/13/10560",
    "https://www.mdpi.com/2077-1312/11/6/1234",
    "https://reference.dcsa.org/content/standards/releases/port-call/v2/pc-v2-purpose-and-scope",
]


def quarter(hours):
    return round(hours * 4) / 4


def ship_record(rng, sid, eta):
    vessel_class = rng.choices((0, 1, 2), weights=(35, 40, 25))[0]
    length, draft, cargo, qc, min_qc, stay = (
        ((160, 230), (7.5, 10.5), (520, 2200), (2, 3), 1, (45, 48)),
        ((230, 320), (10.5, 13.8), (1350, 4500), (4, 5), 2, (45, 48)),
        ((320, 400), (14.1, 16.5), (2750, 7350), (5, 7), 3, (48, 50)),
    )[vessel_class]
    return dict(id=sid, eta=eta, etd=min(PHYSICAL.horizon, eta + rng.randint(*stay)),
                length=rng.randint(*length), draft=round(rng.uniform(*draft), 1),
                cargo_teu=rng.randint(*cargo), qc=(cranes := rng.randint(*qc)),
                min_qc=min_qc, max_qc=cranes, productivity=72,
                setup_hours=rng.choice((0.5, 0.75, 1, 1.5, 2)),
                priority=rng.randint(1, 5),
                preferred_terminal="B" if vessel_class == 2 or rng.random() < 0.38 else "A")


def make_baseline(rng, ships):
    """Place ships from the initial forecasts using priority and first-fit berth packing."""
    grid, step = SETTINGS.berth_grid, SETTINGS.time_step
    origins = {tid: grid * rng.randrange(int(t.length / grid * 0.65)) for tid, t in TERMINALS.items()}
    plan = {}
    order = sorted(ships.values(), key=lambda s: (s.eta, -s.priority, s.id))
    for ship in order:
        terminals = sorted(TERMINALS.values(), key=lambda t: (t.id != ship.preferred_terminal, t.id))
        eligible = [t for t in terminals if t.depth >= ship.draft]
        first_tick = math.ceil((ship.eta - EPS) / step)
        last_tick = math.floor((ship.etd - ship.duration + EPS) / step)
        for tick in range(first_tick, last_tick + 1):
            start = tick * step
            end = start + ship.duration
            for terminal in eligible:
                occupied = [a for a in plan.values() if a.terminal_id == terminal.id
                            and a.start < end - EPS and start < a.end - EPS]
                # A feasible segment can start at the quay origin, the selected
                # berth preference, or the rounded-up right edge of a blocker.
                positions = {0, origins[terminal.id]}
                positions.update(grid * math.ceil((a.x + spatial_length(ships[a.ship_id], PHYSICAL) - EPS) / grid)
                                 for a in occupied)
                for x in sorted(positions, key=lambda x: (x < origins[terminal.id], x)):
                    a = Assignment(ship.id, terminal.id, x, start, end)
                    if fits(a, plan, ships, TERMINALS, PHYSICAL):
                        plan[ship.id] = a
                        break
                if ship.id in plan:
                    break
            if ship.id in plan:
                break
        if ship.id not in plan:
            return None
    return plan


def eta_proposal(rng, ship, booking, issue, regime, shared):
    mean, spread, forecast_spread = ERRORS[regime]
    cap = math.floor(4 * (ship.etd - ship.duration - 0.25)) / 4
    if cap <= issue + 0.5:
        return None
    delay = rng.normalvariate(mean + shared, spread)
    ata = quarter(max(issue + 0.5, min(cap, ship.eta + max(-24, min(32, delay)))))
    scale = min(1.25, max(0.5, math.sqrt((ata - issue) / 24)))
    forecast = quarter(max(issue + 0.5, min(cap, ata + rng.normalvariate(0, forecast_spread * scale))))
    if forecast == ship.eta or max(booking.start, forecast) + ship.duration > ship.etd + EPS:
        return None
    return dict(time=issue, ship_id=ship.id, old_eta=ship.eta, new_eta=forecast, ata=ata)


def projected_conflicts(update, ships, plan):
    sid, eta = update["ship_id"], update["new_eta"]
    original = plan[sid]
    delay = max(0, eta - original.start)
    if not delay:
        return []
    moved = replace(original, start=original.start + delay, end=original.end + delay)
    kinds = []
    if any(overlaps(moved, other, ships, PHYSICAL) for k, other in plan.items() if k != sid):
        kinds.append("berth")
    if any(any(a.ship_id == sid for a in active)
           for _, _, _, active in qc_overloads(dict(plan, **{sid: moved}), ships, TERMINALS)):
        kinds.append("qc")
    return kinds


def make_case(rng, case_id, kind, regime, experiment, weekly_size):
    now = quarter(rng.uniform(12, 46))
    if weekly_size:
        count = weekly_size
    else:
        low, high = rng.choice(((12, 19), (20, 28), (29, 38)))
        count = rng.randint(low, high)
    past = rng.randint(3, 7)
    imminent = rng.randint(2, 4)
    wave_centers = [now + rng.uniform(lo, hi) for lo, hi in ((6, 11), (13, 21), (23, 32), (35, 49))]
    records = []
    for i in range(count):
        if i < past:
            eta = max(0, now - rng.uniform(1, 15))
        elif i < past + imminent:
            eta = now + rng.uniform(0.5, 6)
        elif weekly_size and rng.random() < 0.57:
            eta = rng.uniform(now + 4, 139)
        else:
            eta = rng.normalvariate(rng.choice(wave_centers), rng.uniform(1.3, 4.5))
            eta = max(now + 3, eta)
        records.append(ship_record(rng, f"{case_id}-V{i + 1:03}", quarter(eta)))
    rng.shuffle(records)  # Assignment order and padded slot order are independent.
    ships = {record["id"]: vessel(record)[0] for record in records}
    plan = make_baseline(rng, ships)
    if plan is None:
        return None, "baseline_infeasible"
    raw = dict(scenario_id=case_id, now=now, terminals=[asdict(t) for t in TERMINALS.values()],
               experiment=experiment.record(), config={"safety_ratio": PHYSICAL.safety_ratio},
               ships=records, assignments=[asdict(plan[sid]) for sid in sorted(plan)],
               transfer_times=TRANSFERS)
    frozen = now + experiment.freeze_hours
    if kind == "frozen_eta_conflict":
        future = [s for s in ships.values() if now < s.eta and plan[s.id].start + 2 < s.etd - s.duration]
        candidates = [s for s in future if plan[s.id].start <= frozen]
        if not candidates and experiment.freeze_hours < 0.5 and future:
            candidates = [min(future, key=lambda s: plan[s.id].start)]
            raw["frozen"] = [candidates[0].id]
        if not candidates:
            return None, "no_frozen_booking"
        ship = rng.choice(candidates)
        eta = plan[ship.id].start + quarter(rng.uniform(0.5, min(5, ship.etd - ship.duration - plan[ship.id].start)))
        updates = [dict(time=now, ship_id=ship.id, old_eta=ship.eta, new_eta=eta, ata=eta)]
        first_conflict = []
        external = []
    else:
        shared = rng.normalvariate(0, 2.6) if regime == "disruption" else 0
        pool = [s for s in ships.values() if s.eta > max(frozen + 0.5, now + 3)]
        rng.shuffle(pool)
        needs_conflict = kind != "eta_no_conflict"
        primary = None
        for ship in pool:
            proposal = eta_proposal(rng, ship, plan[ship.id], now, regime, shared)
            if proposal is not None:
                conflicts = projected_conflicts(proposal, ships, plan)
                if bool(conflicts) == needs_conflict:
                    primary, first_conflict = proposal, conflicts
                    break
        if primary is None:
            return None, "no_matching_eta_revision"
        updates, external = [primary], []
        if needs_conflict:
            # Keep the trace before any revised forecast or hidden ATA. This
            # ensures the offline controller cannot infer those arrivals early.
            last_issue = min(now + rng.choice((2.5, 3.5, 4.5, 6)), primary["old_eta"] - 0.25,
                             primary["new_eta"] - 0.25, primary["ata"] - 0.25)
            other_issues = [quarter(now + rng.uniform(0.5, last_issue - now))
                            for _ in range(rng.randint(1, 4))] if last_issue >= now + 0.5 else []
            used = {primary["ship_id"]}
            for issue in sorted(other_issues):
                for ship in pool:
                    if ship.id in used or ship.eta <= max(last_issue, issue + experiment.freeze_hours):
                        continue
                    proposal = eta_proposal(rng, ship, plan[ship.id], issue, regime, shared)
                    if proposal and min(proposal["new_eta"], proposal["ata"]) > last_issue:
                        updates.append(proposal)
                        used.add(ship.id)
                        break
            for prior in list(updates):
                if rng.random() >= 0.62:
                    continue
                issue = prior["time"] + quarter(rng.uniform(0.5, 2.5))
                if issue > last_issue or prior["new_eta"] <= issue + experiment.freeze_hours:
                    continue
                _, _, spread = ERRORS[regime]
                closer = prior["ata"] + 0.45 * (prior["new_eta"] - prior["ata"]) + rng.normalvariate(0, 0.28 * spread)
                ship = ships[prior["ship_id"]]
                if (last_issue < quarter(closer) <= ship.etd - ship.duration - 0.25
                        and quarter(closer) != prior["new_eta"]):
                    updates.append(dict(time=issue, ship_id=ship.id, old_eta=prior["new_eta"],
                                        new_eta=quarter(closer), ata=prior["ata"]))
            if last_issue >= now + 1 and rng.random() < 0.22:
                issue = quarter(rng.uniform(now + 0.5, last_issue))
                external.append(dict(type="arrival", time=issue, ship=ship_record(rng, f"{case_id}-NEW", issue)))
    events = [dict(type="eta_updated", time=u["time"], ship_id=u["ship_id"], new_eta=u["new_eta"]) for u in updates]
    events.extend(external)
    events.sort(key=lambda e: e["time"])
    raw.update(events=events, until=events[-1]["time"])
    reference = Controller(Snapshot(raw, experiment, SETTINGS)).run(events, until=raw["until"])
    eta_replans = sum("eta_updated" in row["trigger_types"] for row in reference["events"])
    decisions = sum(row["planning"]["decisions"] for row in reference["events"] if "planning" in row)
    status = "success" if reference["success"] else reference["events"][-1].get("status", "planning_failure")
    expected = "frozen_eta_conflict" if kind == "frozen_eta_conflict" else "success"
    if status != expected or (kind in ("eta_conflict", "weekly_eta_conflict") and not (eta_replans and decisions)):
        return None, status if status != "success" else "no_learning_transitions"
    if kind == "eta_no_conflict" and eta_replans:
        return None, "unexpected_conflict"
    updates.sort(key=lambda u: u["time"])
    entry = dict(id=case_id, kind=kind, regime=regime, ships=count, new_ships=len(external),
                 eta_updates=len(updates), first_conflict=first_conflict, expected_status=expected,
                 reference_eta_replans=eta_replans, reference_decisions=decisions)
    return (raw, updates, entry), None


def generate_case(task):
    split, i, case_seed, experiment = task
    weekly_size = None
    if split == "stress":
        kind = "weekly_eta_conflict" if i % 5 < 3 else "frozen_eta_conflict"
        if kind == "weekly_eta_conflict":
            weekly_size = (85, 90, 95, 100)[(i // 5 * 3 + i % 5) % 4]
    else:
        kind = "eta_no_conflict" if split != "train" and i % 5 == 4 else "eta_conflict"
    case_id = f"{split}-{i + 1:04}"
    rng = random.Random(case_seed)
    regime = rng.choices(tuple(ERRORS), weights=(56, 32, 12) if split != "stress" else (25, 35, 40))[0]
    rejected = Counter()
    for attempt in range(1, 201):
        case, reason = make_case(rng, case_id, kind, regime, experiment, weekly_size)
        if case is not None:
            raw, updates, entry = case
            return raw, updates, dict(entry, seed=f"{case_seed:016x}", attempts=attempt), rejected
        rejected[f"{split}/{reason}"] += 1
    raise ValueError(f"Could not generate {case_id} after {attempt} attempts ({reason})")


def generate(output, counts, seed, freeze_hours, workers=1):
    experiment = Experiment(freeze_hours=freeze_hours)
    splits, audit, rejected = {}, [], Counter()
    master = random.Random(seed)
    output = Path(output).resolve()
    if output.exists():
        raise ValueError(f"Choose a new dataset directory: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    pool = ProcessPoolExecutor(max_workers=workers) if workers > 1 else nullcontext()
    with tempfile.TemporaryDirectory(prefix=".eta-build-", dir=output.parent) as working, pool as executor:
        root = Path(working)
        for split in SPLITS:
            entries = splits[split] = []
            (root / split).mkdir()
            split_rng = random.Random(master.getrandbits(64))
            tasks = [(split, i, split_rng.getrandbits(64), experiment) for i in range(counts[split])]
            results = executor.map(generate_case, tasks, chunksize=4) if executor else map(generate_case, tasks)
            for i, (raw, updates, entry, retries) in enumerate(results):
                rejected.update(retries)
                case_id, kind, regime = entry["id"], entry["kind"], entry["regime"]
                filename = f"{split}/{case_id}.json"
                (root / filename).write_text(json.dumps(raw, indent=2, allow_nan=False) + "\n", encoding="utf-8")
                entries.append(dict(entry, path=filename))
                sequences = Counter()
                for update in updates:
                    sequences[update["ship_id"]] += 1
                    audit.append(dict(scenario_id=case_id, split=split, kind=kind, regime=regime,
                                      **update, revision=sequences[update["ship_id"]],
                                      delta_hours=update["new_eta"] - update["old_eta"],
                                      actual_lead_hours=update["ata"] - update["time"]))
                if (i + 1) % 100 == 0 or i + 1 == counts[split]:
                    print(f"{split}: {i + 1}/{counts[split]}", flush=True)
        with (root / "eta_updates.jsonl").open("w", encoding="utf-8") as stream:
            for row in audit:
                stream.write(json.dumps(row, allow_nan=False) + "\n")
        statistics_by_split = {}
        for split, entries in splits.items():
            rows = [row for row in audit if row["split"] == split]
            if not rows:
                continue
            statistics_by_split[split] = dict(
                scenarios=len(entries), eta_updates=len(rows), kind=dict(Counter(e["kind"] for e in entries)),
                regimes=dict(Counter(e["regime"] for e in entries)),
                positive_updates=sum(row["delta_hours"] > 0 for row in rows),
                negative_updates=sum(row["delta_hours"] < 0 for row in rows),
                repeat_updates=sum(row["revision"] > 1 for row in rows),
                new_ship_arrivals=sum(e["new_ships"] for e in entries),
                old_eta_mae_hours=round(statistics.mean(abs(row["old_eta"] - row["ata"]) for row in rows), 3),
                new_eta_mae_hours=round(statistics.mean(abs(row["new_eta"] - row["ata"]) for row in rows), 3),
                reference_eta_replans=sum(e["reference_eta_replans"] for e in entries),
                reference_decisions=sum(e["reference_decisions"] for e in entries),
            )
        manifest = dict(format=FORMAT, synthetic=True, seed=seed, units="hours from scenario origin",
                        experiment=experiment.record(), sources=SOURCES, statistics=statistics_by_split,
                        rejected_attempts=dict(rejected), splits=splits)
        (root / "manifest.json").write_text(json.dumps(manifest, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        root.replace(output)
    print(json.dumps(statistics_by_split, indent=2), flush=True)
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path(__file__).resolve().parents[1] / "datasets" / "eta_v1")
    parser.add_argument("--seed", type=int, default=20261112)
    parser.add_argument("--freeze-hours", type=float, default=2.0)
    parser.add_argument("--workers", type=int, default=min(4, os.cpu_count() or 1))
    for split, count in DEFAULT_COUNTS.items():
        parser.add_argument(f"--{split}", type=int, default=count)
    args = parser.parse_args()
    counts = {split: getattr(args, split) for split in SPLITS}
    if counts["train"] < 1 or min(counts.values()) < 0 or args.workers < 1:
        parser.error("train and workers must be positive; other split sizes must be nonnegative")
    try:
        generate(args.output, counts, args.seed, args.freeze_hours, args.workers)
    except (ValueError, OSError) as error:
        parser.exit(1, f"Error: {error}\n")


if __name__ == "__main__":
    main()
