"""Read the Specialist task's export exclusions, including for saved acceptance runs."""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "specialist/scripts/utils"))
from after_processing_exclusions import read_exclusions


def report_exclusions(report):
    params = report.with_name("parameters.txt")
    settings = dict(line.split("=", 1) for line in params.read_text().splitlines() if "=" in line)
    return read_exclusions(Path(settings["dataset"]))


def acceptance_exclusions(run):
    settings = run / "settings.json"
    if settings.is_file():
        dataset = json.loads(settings.read_text()).get("dataset")
        if dataset:
            return read_exclusions(Path(dataset))
    # Older acceptance runs recorded the scoring run in each trial's input.json.
    for path in sorted(run.glob("trial_*/input.json")):
        entry = json.loads(path.read_text())
        for key in ("source_state", "state"):
            if entry.get(key):
                for parent in Path(entry[key]).parents:
                    if parent.name == "single" and parent.parent.is_dir():
                        return read_exclusions(parent.parent)
        if entry.get("scoring_run"):
            report = Path(entry["scoring_run"]) / "summary.csv"
            if report.with_name("parameters.txt").is_file():
                return report_exclusions(report)
    return set()


def derived_episodes(source, dest, info):
    """Copy retained videos and reindex the corresponding tables for a derived export."""
    import os
    import shutil
    import pyarrow as pa
    import pyarrow.parquet as pq

    excluded = acceptance_exclusions(Path(info["source_acceptance"]))
    episodes = [json.loads(line) for line in (source / "meta/episodes.jsonl").read_text().splitlines()]
    kept = [ep for ep in episodes if ep["trial"] not in excluded]
    if not kept:
        raise ValueError("No eligible trials remain for dataset export")
    shutil.copytree(source / "meta", dest / "meta")
    offset = 0
    for i, ep in enumerate(kept):
        old = ep["episode_index"]
        old_fmt = dict(episode_index=old, episode_chunk=old // info["chunks_size"], video_key="observation.images.wrist")
        fmt = dict(episode_index=i, episode_chunk=i // info["chunks_size"], video_key="observation.images.wrist")
        table = pq.read_table(source / info["data_path"].format(**old_fmt))
        if old != i or table["index"][0].as_py() != offset:
            for key, values in (("episode_index", [i] * len(table)), ("index", range(offset, offset + len(table)))):
                table = table.set_column(table.schema.get_field_index(key), key, pa.array(values, type=table.schema.field(key).type))
        src_video = source / info["video_path"].format(**old_fmt)
        video = dest / info["video_path"].format(**fmt)
        video.parent.mkdir(parents=True, exist_ok=True)
        if src_video.stat().st_dev == video.parent.stat().st_dev:
            os.link(src_video.resolve(strict=True), video)
        else:
            shutil.copyfile(src_video, video)
        ep["episode_index"] = i
        out = dest / info["data_path"].format(**fmt)
        out.parent.mkdir(parents=True, exist_ok=True)
        yield ep, table, out
        offset += len(table)
    ntrain = sum(ep["split"] == "train" for ep in kept)
    info.update(total_frames=offset, total_episodes=len(kept), total_videos=len(kept),
                total_chunks=1 + (len(kept) - 1) // info["chunks_size"],
                splits={"train": f"0:{ntrain}", "val": f"{ntrain}:{len(kept)}"})
    (dest / "meta/episodes.jsonl").write_text("".join(json.dumps(ep) + "\n" for ep in kept))
