"""Shared calibration and evaluation inputs of the Gemma 4 builder: manifest, hash verification, rehydration.

Every input the IQ3 and Hessian-feedback presets read besides the model is either a pinned public download or a
deterministic function of one (`gemma4_build_inputs.json` records source, pinned revision, size, SHA-256, the code
that derives it and its seed). Raw corpora are never committed: the forum text is CC-BY-4.0 and 305 MB.

* `verify` hashes the cached copies and reports ok / missing / wrong / custom (a text without a pin).
* `fetch` rehydrates a pinned input that is missing or wrong from its pinned source. A wrong file is moved aside as
  `<name>.rejected-<sha8>` and kept, never deleted or overwritten.
* The builder runs the same verification before its first step on every start (`collect`), records what it found in
  `<work>/inputs-manifest.json` and the build receipt, and never removes or rewrites an explicit external input.

`python -m tools.convert.gemma4_build_inputs {manifest,verify,fetch}`.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
import hashlib
import json
import os
from pathlib import Path
import sys
import time

REPO_ROOT = Path(__file__).resolve().parents[2]
SCHEMA = "infernix.gemma4-build-inputs/v1"
RECORD_SCHEMA = "infernix.gemma4-build-inputs-record/v1"
MANIFEST_FILE = Path(__file__).with_name("gemma4_build_inputs.json")
SUPPORT_FILES = (
    "tools/eval/roleplay_heldout/excluded_threads.json",
    "tools/eval/roleplay_calibration/fresh_heldout_threads.json",
    "tools/eval/roleplay_calibration/calibration_threads.json",
)
PUBLIC_CALIBRATION_PARQUET_BYTES = 12_083_615  # eaddario/imatrix-calibration@e87ed55 combined_en_large.parquet (LFS size)
PUBLIC_CALIBRATION_TEXT_BYTES = 20_360_187
HASH_BLOCK = 8 * 1024 * 1024
REHYDRATE_PUBLIC = "python -m tools.convert.gemma4_build_inputs fetch --public-calibration FILE"
REHYDRATE_FORUM = "python -m tools.convert.gemma4_build_inputs fetch --rp-raw DIR"


@dataclass(frozen=True)
class InputStatus:
    """One input as found on disk. state: ok (matches its pin), missing, wrong (differs from its pin), custom (no pin
    applies, hash recorded) or rehydrated (restored from the pinned source just now)."""

    id: str
    path: str
    state: str
    bytes: int | None
    sha256: str | None
    expected_sha256: str | None = None
    detail: str = ""

    def as_json(self) -> dict:
        return {key: value for key, value in asdict(self).items() if value not in (None, "")}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while chunk := stream.read(HASH_BLOCK):
            digest.update(chunk)
    return digest.hexdigest()


def forum_sources():
    """The six pinned raw forum parquet files (`tools.eval.roleplay_heldout.pins.SOURCES`)."""
    from tools.eval.roleplay_heldout import pins

    return pins.SOURCES


# ---------------------------------------------------------------- manifest


def committed_file_facts() -> dict[str, dict]:
    return {name: {"bytes": (REPO_ROOT / name).stat().st_size, "sha256": sha256_file(REPO_ROOT / name)}
            for name in SUPPORT_FILES}


def current_manifest() -> dict:
    """The manifest as the code defines it today; `gemma4_build_inputs.json` is this, committed."""
    from tools.eval.roleplay_calibration import pins as calibration
    from tools.eval.roleplay_heldout import pins as heldout

    from . import gemma4_build as build

    return {
        "schema": SCHEMA,
        "policy": {
            "raw_corpora_committed": False,
            "reason": "the forum text is CC-BY-4.0 forum members' writing (305 MB as raw parquet) and the public "
                      "calibration text is a 20 MB derivative; only manifests and tooling are committed, every "
                      "corpus is rebuilt from its pinned source",
            "verification": "SHA-256 of every cached input on every builder start; a missing or wrong pinned file is "
                            "rehydrated from its pinned source (a wrong file is kept as <name>.rejected-<sha8>); an "
                            "explicit external input is never removed, moved or rewritten by a build step",
        },
        "inputs": {
            "public-calibration": {
                "role": "calibration: the default importance-matrix corpus of the IQ3 presets (generic English)",
                "license": "MIT (dataset card)",
                "source": {
                    "kind": "huggingface-dataset", "repo": build.CALIBRATION_REPO,
                    "revision": build.CALIBRATION_REVISION, "file": build.CALIBRATION_FILE,
                    "url": build.CALIBRATION_URL, "bytes": PUBLIC_CALIBRATION_PARQUET_BYTES,
                    "sha256": build.CALIBRATION_PARQUET_SHA256,
                },
                "derived": {
                    "file": "calibration/source.txt (or any file passed as --calibration-text)",
                    "bytes": PUBLIC_CALIBRATION_TEXT_BYTES, "sha256": build.CALIBRATION_TEXT_SHA256,
                    "code": "tools.convert.gemma4_build.export_author_text",
                    "recipe": "parquet `content` column joined by newlines, CP437 round trip, UTF-8 BOM, CRLF line "
                              "ends (byte-exact replay of the campaign export)",
                    "seed": None,
                },
                "rehydrate": REHYDRATE_PUBLIC,
            },
            "roleplay-forum-raw": {
                "role": "source of every roleplay corpus (calibration, Hessian windows, held-out evaluation)",
                "license": heldout.LICENSE,
                "attribution": heldout.ATTRIBUTION,
                "source": {
                    "kind": "huggingface-dataset", "repo": heldout.DATASET, "revision": heldout.REVISION,
                    "url": heldout.DATASET_URL,
                    "files": [{"stratum": source.stratum, "file": source.filename, "bytes": source.size,
                               "sha256": source.sha256, "markup": source.kind} for source in heldout.SOURCES],
                },
                "rehydrate": REHYDRATE_FORUM,
            },
            "roleplay-calibration-corpus": {
                "role": "calibration: RP Hessian windows of the feedback preset and the roleplay imatrix corpus",
                "derived_from": "roleplay-forum-raw",
                "corpus_id": calibration.CORPUS_ID,
                "code": {"selection": "tools/eval/roleplay_calibration/corpus.py",
                         "cleaning": "tools/eval/roleplay_heldout/cleaning.py",
                         "selection_version": calibration.SELECTION_VERSION,
                         "filter_version": heldout.FILTER_VERSION},
                "seed": calibration.SEED, "quotas": dict(calibration.QUOTAS), "reserve": calibration.RESERVE,
                "published_corpus_sha256": calibration.PUBLISHED_CORPUS_SHA256,
                "published_source_sha256": calibration.PUBLISHED_SOURCE_SHA256,
                "reproduces_when": "the --rp-against texts remove no candidate thread (the shingle check replaces a "
                                   "removed thread by the next one in hash order, which is a different corpus); "
                                   "rp-corpus/provenance.json holds the hashes of the corpus a build actually made",
                "committed": False,
            },
            "roleplay-heldout-fresh": {
                "role": "evaluation only (never calibration): the 36-thread fresh held-out corpus",
                "derived_from": "roleplay-forum-raw",
                "corpus_id": heldout.CORPUS_ID,
                "code": {"selection": "tools/eval/roleplay_heldout/corpus.py",
                         "cleaning": "tools/eval/roleplay_heldout/cleaning.py",
                         "selection_version": heldout.SELECTION_VERSION,
                         "filter_version": heldout.FILTER_VERSION},
                "seed": heldout.SEED, "per_stratum": heldout.PER_STRATUM,
                "published_corpus_sha256": heldout.PUBLISHED_CORPUS_SHA256,
                "rebuild": "python -m tools.eval.roleplay_heldout build --raw DIR --out DIR",
                "committed": False,
            },
            "roleplay-camp-evaluation-texts": {
                "role": "evaluation texts passed as --rp-against (the earlier development, long-context and "
                        "confirmation sets): thread-disjointness inputs of every roleplay corpus",
                "pinned": False,
                "recorded": "the builder hashes every --rp-against file on every start and stores the per-input "
                            "aggregate in <work>/inputs-manifest.json and the build receipt; a text that changes "
                            "after the corpus was drawn is refused on resume",
                "thread_exclusion_lists": "committed_files (URL lists of the sets whose text is not committed)",
                "committed": False,
            },
        },
        "committed_files": committed_file_facts(),
    }


def manifest_text(manifest: dict) -> str:
    return json.dumps(manifest, indent=2, ensure_ascii=False) + "\n"


def committed_manifest() -> dict:
    return json.loads(MANIFEST_FILE.read_text(encoding="utf-8"))


# ---------------------------------------------------------------- verification


def _status(input_id: str, path: Path, expected_bytes: int | None, expected_sha256: str | None) -> InputStatus:
    if not path.is_file():
        return InputStatus(input_id, str(path), "missing", None, None, expected_sha256, "not a file")
    size = path.stat().st_size
    digest = sha256_file(path)
    if expected_sha256 is None:
        return InputStatus(input_id, str(path), "custom", size, digest, None, "no pin applies; hash recorded")
    if (expected_bytes is not None and size != expected_bytes) or digest != expected_sha256:
        return InputStatus(input_id, str(path), "wrong", size, digest, expected_sha256,
                           f"sha256 {digest} (pinned {expected_sha256}), {size} bytes")
    return InputStatus(input_id, str(path), "ok", size, digest, expected_sha256)


def verify_forum_raw(raw: Path) -> list[InputStatus]:
    return [_status(f"roleplay-forum-raw/{source.stratum}", raw / source.filename, source.size, source.sha256)
            for source in forum_sources()]


def verify_public_calibration(path: Path) -> InputStatus:
    """A calibration text file: ok when it is the pinned public text, custom for any other file."""
    from . import gemma4_build as build

    status = _status("public-calibration", path, None, None)
    if status.state == "custom" and status.sha256 == build.CALIBRATION_TEXT_SHA256:
        return InputStatus(status.id, status.path, "ok", status.bytes, status.sha256, status.sha256,
                           "the pinned public English corpus")
    return status


def verify_support_files(manifest: dict | None = None) -> list[InputStatus]:
    pinned = (manifest or committed_manifest())["committed_files"]
    return [_status(f"committed/{name}", REPO_ROOT / name, facts["bytes"], facts["sha256"])
            for name, facts in pinned.items()]


def hash_against(paths) -> list[dict]:
    """Per `--rp-against` input: file count, bytes and an aggregate SHA-256 over (relative name, file hash) pairs.

    A directory contributes its `*.txt` files recursively, as the shingle check does."""
    records = []
    for path in paths:
        path = Path(path)
        if path.is_dir():
            files = sorted(item for item in path.rglob("*.txt") if item.is_file())
            names = [item.relative_to(path).as_posix() for item in files]
        elif path.is_file():
            files, names = [path], [path.name]
        else:
            raise RuntimeError(f"--rp-against {path} does not exist: pass the evaluation or earlier calibration texts "
                               "this build must stay disjoint from (a file, or a directory of *.txt)")
        aggregate, total = hashlib.sha256(), 0
        for name, item in zip(names, files):
            aggregate.update(f"{name}\0{sha256_file(item)}\n".encode("utf-8"))
            total += item.stat().st_size
        records.append({"path": str(path), "kind": "directory" if path.is_dir() else "file", "files": len(files),
                        "bytes": total, "sha256": aggregate.hexdigest()})
    return records


# ---------------------------------------------------------------- rehydration


def quarantine(path: Path, digest: str) -> Path:
    """Move a file aside as `<name>.rejected-<sha8>` (numbered when that exists); the bytes are kept."""
    target = path.with_name(f"{path.name}.rejected-{digest[:8]}")
    number = 1
    while target.exists():
        number += 1
        target = path.with_name(f"{path.name}.rejected-{digest[:8]}-{number}")
    os.replace(path, target)
    return target


def rehydrate_forum_raw(raw: Path, log=print) -> list[InputStatus]:
    """Make every pinned raw forum file in `raw` match its pin: verify, keep a wrong file aside, download the rest."""
    from tools.eval.roleplay_heldout import pins
    from tools.eval.roleplay_heldout.fetch import fetch_file

    result = []
    for source, status in zip(forum_sources(), verify_forum_raw(raw)):
        if status.state == "ok":
            result.append(status)
            continue
        if status.state == "wrong":
            kept = quarantine(Path(status.path), status.sha256 or "unknown")
            log(f"{source.filename}: differs from the pin ({status.detail}); kept as {kept.name}")
        log(f"{source.filename}: rehydrating from {pins.DATASET}@{pins.REVISION[:12]}")
        try:
            fetch_file(source, raw, pins.ENDPOINT, pins.DATASET, pins.REVISION)
        except (OSError, SystemExit) as error:
            raise RuntimeError(
                f"cannot rehydrate {source.filename} from the pinned revision of {pins.DATASET}: {error}. "
                f"Restore the file by hand ({REHYDRATE_FORUM}) and rerun") from error
        fixed = _status(status.id, raw / source.filename, source.size, source.sha256)
        result.append(InputStatus(fixed.id, fixed.path, "rehydrated" if fixed.state == "ok" else fixed.state,
                                  fixed.bytes, fixed.sha256, fixed.expected_sha256, fixed.detail))
    return result


def rehydrate_public_calibration(path: Path, log=print) -> InputStatus:
    """Make `path` the pinned public calibration text: verify, keep a wrong file aside, download and export."""
    from . import gemma4_build as build

    status = verify_public_calibration(path)
    if status.state == "ok":
        return status
    if path.is_file():
        kept = quarantine(path, status.sha256 or "unknown")
        log(f"{path.name}: is not the pinned public text; kept as {kept.name}")
    path.parent.mkdir(parents=True, exist_ok=True)
    parquet = path.with_name(path.name + ".source.parquet")
    try:
        parquet.unlink(missing_ok=True)
        build.download_pinned(build.CALIBRATION_URL, parquet, build.CALIBRATION_PARQUET_SHA256, log)
        build.export_author_text(parquet, path, expected_sha256=build.CALIBRATION_TEXT_SHA256)
    finally:
        parquet.unlink(missing_ok=True)
    fixed = verify_public_calibration(path)
    return InputStatus(fixed.id, fixed.path, "rehydrated" if fixed.state == "ok" else fixed.state, fixed.bytes,
                       fixed.sha256, fixed.expected_sha256, fixed.detail)


# ---------------------------------------------------------------- the builder's start-of-run verification


def uses_forum_raw(cfg) -> bool:
    """The feedback preset always registers against the forum corpus; the forum presets collect their imatrix from it."""
    return bool(cfg.preset.feedback or cfg.preset.imatrix_corpus == "roleplay")


def imatrix_is_roleplay(cfg) -> bool:
    return cfg.imatrix_corpus == "roleplay" if cfg.preset.feedback else cfg.preset.imatrix_corpus == "roleplay"


def _against_changed(old: list[dict], new: list[dict]) -> list[str]:
    before = {item["path"]: item["sha256"] for item in old}
    after = {item["path"]: item["sha256"] for item in new}
    return sorted(path for path in before.keys() | after.keys() if before.get(path) != after.get(path))


def collect(cfg, *, previous: dict | None = None, log=print) -> dict:
    """Verify (and where pinned, rehydrate) every shared input of a build; returns the record stored with the work dir.

    Raises RuntimeError naming the cause and the next action. Reads inputs; the only writes are a rehydrated pinned
    file or a wrong pinned file kept aside under `--rp-raw`."""
    from . import gemma4_build as build

    manifest = committed_manifest()
    record: dict = {"schema": RECORD_SCHEMA, "created": time.strftime("%Y-%m-%dT%H:%M:%S"),
                    "manifest_sha256": sha256_file(MANIFEST_FILE)}
    if cfg.preset.method == "plain":
        return record
    support = verify_support_files(manifest)
    bad = [item for item in support if item.state != "ok"]
    if bad:
        raise RuntimeError("committed exclusion list(s) differ from the manifest: "
                           + "; ".join(f"{item.path} ({item.state})" for item in bad)
                           + ". Restore them (git checkout) or regenerate gemma4_build_inputs.json deliberately")
    record["committed_files"] = [item.as_json() for item in support]
    if cfg.calibration_text is not None:
        status = verify_public_calibration(cfg.calibration_text)
        if status.state == "missing":
            raise RuntimeError(f"--calibration-text {cfg.calibration_text} is missing: restore the pinned text with "
                               f"`{REHYDRATE_PUBLIC}` (hash-verified, never overwrites), or drop --calibration-text "
                               "so the build downloads the pinned corpus itself")
        record["calibration"] = {"source": "explicit --calibration-text", **status.as_json()}
    elif not imatrix_is_roleplay(cfg):
        record["calibration"] = {
            "source": f"{build.CALIBRATION_REPO}@{build.CALIBRATION_REVISION}",
            "parquet_sha256": build.CALIBRATION_PARQUET_SHA256, "text_sha256": build.CALIBRATION_TEXT_SHA256,
            "state": "pinned; step calibration-source downloads, exports and hash-checks it (a cached copy with a "
                     "different hash is regenerated)"}
    if uses_forum_raw(cfg):
        if cfg.rp_raw is None:
            raise RuntimeError(f"preset {cfg.preset.id} needs --rp-raw (the six pinned raw forum files)")
        cfg.rp_raw.mkdir(parents=True, exist_ok=True)
        dataset = manifest["inputs"]["roleplay-forum-raw"]["source"]
        record["forum_dataset"] = {"repo": dataset["repo"], "revision": dataset["revision"]}
        record["forum_raw"] = [item.as_json() for item in rehydrate_forum_raw(cfg.rp_raw, log)]
        record["against"] = hash_against(cfg.rp_against)
        if previous is not None and previous.get("against"):
            changed = _against_changed(previous["against"], record["against"])
            if changed:
                raise RuntimeError("an evaluation text changed since this work dir recorded it ("
                                   + ", ".join(changed) + "): the roleplay corpus already drawn here was checked "
                                   "against the earlier text. Rerun with the original files or choose a new --work-dir")
    return record


# ---------------------------------------------------------------- command line


def _print_statuses(statuses: list[InputStatus]) -> int:
    failed = 0
    for item in statuses:
        print(f"{item.state:<10} {item.id}  {item.path}" + (f"  ({item.detail})" if item.detail else ""))
        failed += item.state in ("missing", "wrong")
    return 1 if failed else 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m tools.convert.gemma4_build_inputs",
                                     description=__doc__.split("\n\n")[0])
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("manifest", help="print the manifest the code defines (the committed file is this output)")
    for name, text in (("verify", "hash cached inputs against their pins; exit 1 on a missing or wrong pinned file"),
                       ("fetch", "rehydrate missing or wrong pinned inputs from the pinned sources (a wrong file is "
                                 "kept aside)")):
        p = sub.add_parser(name, help=text)
        p.add_argument("--rp-raw", type=Path, help="directory of the six raw forum parquet files")
        p.add_argument("--public-calibration", type=Path, help="path of the pinned public calibration text")
        if name == "verify":
            p.add_argument("--against", type=Path, action="append", default=[],
                           help="evaluation text (file or directory of *.txt) to hash; repeatable")
    args = parser.parse_args(argv)
    if args.command == "manifest":
        sys.stdout.write(manifest_text(current_manifest()))
        return 0
    if not args.rp_raw and not args.public_calibration and not getattr(args, "against", None):
        parser.error("name something to act on: --rp-raw, --public-calibration or --against")
    statuses: list[InputStatus] = []
    try:
        if args.command == "verify":
            statuses += verify_forum_raw(args.rp_raw) if args.rp_raw else []
            statuses += [verify_public_calibration(args.public_calibration)] if args.public_calibration else []
            for record in hash_against(args.against):
                print(f"recorded   against  {record['path']}  {record['files']} file(s), {record['bytes']} bytes, "
                      f"sha256 {record['sha256']}")
        else:
            statuses += rehydrate_forum_raw(args.rp_raw) if args.rp_raw else []
            statuses += [rehydrate_public_calibration(args.public_calibration)] if args.public_calibration else []
    except RuntimeError as error:
        print(f"infernix: {error}", file=sys.stderr)
        return 1
    return _print_statuses(statuses)


if __name__ == "__main__":
    raise SystemExit(main())
