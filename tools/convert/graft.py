"""Components copied byte for byte from existing v3 artifacts.

Two entry points share one reader:

* ``--graft COMPONENT=ARTIFACT`` during a conversion (``tools.convert``): a drafter (dflash, dflash2) or
  Gemma 4's ``vision`` component is read from an existing artifact and inserted while the new artifact's
  own components are converted.
* ``python -m tools.convert.graft --into ARTIFACT --graft vision=TOWER --out NEW``: every object of an
  existing artifact is copied byte for byte and the grafted component is appended. This is how a shipped
  text-only ``.ninfer`` gains vision without re-running its text conversion (design 4.2, route 1).

The copied component keeps its stored objects, bindings, Uses and resource bytes exactly. A drafter only
proposes tokens the model verifies, so copying one changes acceptance, never output; its bindings and Uses
must be exactly those of a drafter of its config over the new target (``qwen3_5.draft_parameters``). The
vision tower is an input encoder: its bindings and Uses must be exactly those its own record gives
(``gemma4.vision_parameters``), its config must be the target checkpoint's normalized ``vision_config``,
and its ``text_hidden_size`` must equal the target's text hidden size, so a tower of another geometry is
refused here rather than at load.
"""

from __future__ import annotations

import argparse
from contextlib import ExitStack
import json
from copy import deepcopy
from dataclasses import dataclass, field
from math import prod
from pathlib import Path

from tools.artifact.reader import Artifact
from tools.artifact.schema import (
    ResourceObject,
    ResourceSpec,
    TensorObject,
    TensorSpec,
    binding_parts,
)
from tools.artifact.writer import ArtifactWriter, DEFAULT_MAX_FILE_BYTES

from .model import Model
from .qwen3_5 import draft_parameters

GRAFTABLE = ("dflash", "dflash2", "vision")

# The two Gemma 4 text towers the vision component is built for; a record for one of them must describe the
# published tower (design 1.1), not merely bind tensors of a self-consistent shape.
_VISION_TEXT_HIDDEN = (5376, 2816)
_VISION_TOWER = {
    "hidden_size": 1152,
    "num_hidden_layers": 27,
    "patch_size": 16,
    "pooling_kernel_size": 3,
}
# The artifact's declared image-token budget is the runtime default and its allowed set is fixed (design 1.6).
_VISION_BUDGETS = (70, 140, 280, 560, 1120)


def _object_ids(binding: dict) -> list[str]:
    if "object" in binding:
        return [binding["object"]]
    return [part["object"] for part in binding["parts"]]


def _record_resources(record: dict) -> dict[str, str]:
    resources = record.get("resources")
    if resources is None:
        return {}
    if not isinstance(resources, dict) or any(
        not isinstance(role, str) or not isinstance(object_id, str) for role, object_id in resources.items()
    ):
        raise ValueError("a grafted component's resources must map roles to object ids")
    return dict(resources)


@dataclass(frozen=True, slots=True)
class Graft:
    """One component's record, bindings, Uses, objects and resources in an open source artifact."""

    component: str
    artifact: Artifact
    record: dict
    bindings: dict
    uses: tuple[dict, ...]
    objects: tuple[str, ...]
    resources: tuple[str, ...] = field(default_factory=tuple)

    @classmethod
    def read(cls, artifact: Artifact, component: str) -> Graft:
        if component not in GRAFTABLE:
            raise ValueError(f"--graft copies one of {', '.join(GRAFTABLE)}, not {component!r}")
        directory = artifact.directory
        if component not in directory.components:
            raise ValueError(f"{artifact.path}: no {component} component to graft")
        record = deepcopy(directory.components[component])
        prefix = component + "/"
        bindings = {name: deepcopy(b) for name, b in directory.bindings.items() if name.startswith(prefix)}
        uses = tuple(deepcopy(u) for u in directory.uses if u["parameter"].startswith(prefix))
        for use in uses:
            if not use["input"].startswith(prefix):
                raise ValueError(f"{use['parameter']}@{use['input']}: a grafted component reads only its own inputs")
        objects = {object_id for binding in bindings.values() for object_id in _object_ids(binding)}
        objects |= {
            object_id for use in uses for ref in (use.get("auxiliaries") or {}).values() for object_id in _object_ids(ref)
        }
        resources = tuple(sorted(set(_record_resources(record).values())))
        if objects & set(resources):
            raise ValueError(f"{component}: a resource object is also bound as a tensor")
        # Objects shared with the source's other parameters or Uses cannot move without them.
        for name, binding in directory.bindings.items():
            if not name.startswith(prefix) and objects.intersection(_object_ids(binding)):
                raise ValueError(f"{component}: shares an object with {name}; it cannot be grafted alone")
        for use in directory.uses:
            if use["parameter"].startswith(prefix):
                continue
            for ref in (use.get("auxiliaries") or {}).values():
                if objects.intersection(_object_ids(ref)):
                    raise ValueError(f"{component}: shares an object with the Use of {use['parameter']}; it cannot "
                                     "be grafted alone")
        for object_id in objects:
            if not isinstance(artifact.object(object_id), TensorObject):
                raise ValueError(f"{component}: {object_id} is not a tensor object")
        for object_id in resources:
            if not isinstance(artifact.object(object_id), ResourceObject):
                raise ValueError(f"{component}: {object_id} is not a resource object")
        return cls(component, artifact, record, bindings, uses, tuple(sorted(objects)), resources)

    def check_target(self, text: dict) -> None:
        """The component's config describes this target (drafter geometry, or the Gemma tower over it)."""
        if self.component != "vision":
            return
        config = self.record.get("config")
        if not isinstance(config, dict) or config.get("model_type") != "gemma4_vision":
            raise ValueError(f"grafted {self.component}: its record is not a Gemma 4 vision config")
        if config.get("text_hidden_size") != text.get("hidden_size"):
            raise ValueError(
                f"grafted {self.component}: projects to {config.get('text_hidden_size')}, "
                f"the target text hidden is {text.get('hidden_size')}"
            )
        if text.get("hidden_size") in _VISION_TEXT_HIDDEN:
            for key, value in _VISION_TOWER.items():
                if config.get(key) != value:
                    raise ValueError(f"grafted {self.component}: {key} is {config.get(key)!r}, the Gemma 4 "
                                     f"tower has {value!r}")
            if config.get("default_output_length") not in _VISION_BUDGETS:
                raise ValueError(
                    f"grafted {self.component}: budget {config.get('default_output_length')!r} is not one of "
                    f"{_VISION_BUDGETS}"
                )

    def check(self, model: Model) -> None:
        """The bindings and Uses are exactly those of this component over ``model``."""
        if self.component not in model.grafted:
            raise ValueError(f"{self.component}: build the model with this graft's record")
        if self.component in ("dflash", "dflash2"):
            expected = draft_parameters(model.components[self.component]["config"], model.config, self.component)
        else:
            from .gemma4 import vision_parameters

            self.check_target(model.config)
            expected = vision_parameters(self.record["config"], model.config)
        if set(self.bindings) != set(expected):
            missing = sorted(set(expected) - set(self.bindings))[:4]
            extra = sorted(set(self.bindings) - set(expected))[:4]
            raise ValueError(f"grafted {self.component}: bindings differ from its config (missing {missing}, "
                             f"extra {extra})")
        objects = self.artifact.by_id
        for name, parameter in expected.items():
            elements = sum(end - begin for _, begin, end in binding_parts(self.bindings[name], objects, name))
            if elements != prod(parameter.shape):
                raise ValueError(f"grafted {name}: {elements} elements, its shape {parameter.shape} needs "
                                 f"{prod(parameter.shape)}")
            binding = self.bindings[name]
            if "object" in binding and tuple(objects[binding["object"]].shape) != tuple(parameter.shape):
                raise ValueError(f"grafted {name}: stored shape {tuple(objects[binding['object']].shape)}, "
                                 f"its shape {tuple(parameter.shape)} is needed")
        declared = {(u["parameter"], u["input"]) for u in self.uses}
        wanted = {(name, i) for name, parameter in expected.items() for i in parameter.inputs}
        if declared != wanted or len(declared) != len(self.uses):
            raise ValueError(f"grafted {self.component}: its Uses differ from its parameters' inputs")

    def place(self, first: int) -> tuple[list[TensorSpec], dict, list[dict], list[tuple[str, str]]]:
        """Specs, bindings and Uses under new ids ``weight/{first...}``, and (new, source) id pairs."""
        ids = {old: f"weight/{first + i:06d}" for i, old in enumerate(self.objects)}
        specs = []
        for old, new in ids.items():
            obj = self.artifact.object(old)
            specs.append(TensorSpec(new, tuple(obj.shape), obj.format, obj.layout, obj.down_format))
        def remap(binding: dict) -> dict:
            # Whole-object and sliced (parts with ranges) bindings alike; each range is kept.
            binding = deepcopy(binding)
            if "object" in binding:
                binding["object"] = ids[binding["object"]]
            else:
                for part in binding["parts"]:
                    part["object"] = ids[part["object"]]
            return binding

        bindings = {name: remap(binding) for name, binding in self.bindings.items()}
        uses = []
        for use in self.uses:
            use = deepcopy(use)
            if use.get("auxiliaries"):
                use["auxiliaries"] = {role: remap(ref) for role, ref in use["auxiliaries"].items()}
            uses.append(use)
        return specs, bindings, uses, [(new, old) for old, new in ids.items()]

    def resource_specs(self) -> tuple[list[ResourceSpec], list[tuple[str, str]]]:
        """The component's own resources keep their logical ids; (spec, source id) pairs."""
        specs = []
        for object_id in self.resources:
            obj = self.artifact.object(object_id)
            specs.append(ResourceSpec(object_id, obj.bytes, obj.encoding))
        return specs, [(object_id, object_id) for object_id in self.resources]

    def read_resources(self) -> dict[str, bytes]:
        """The component's resources as the target model's resource bytes, under the same object ids."""
        return {object_id: self.artifact.read_object(object_id) for object_id in self.resources}

    def provenance(self) -> dict:
        return {"artifact": str(self.artifact.path), "artifact_id": self.artifact.artifact_id.hex()}


def _specs_of(directory) -> list[TensorSpec | ResourceSpec]:
    return [
        ResourceSpec(obj.id, obj.bytes, obj.encoding)
        if isinstance(obj, ResourceObject)
        else TensorSpec(obj.id, tuple(obj.shape), obj.format, obj.layout, obj.down_format)
        for obj in directory.objects
    ]


def _next_weight_index(directory) -> int:
    indices = [
        int(obj.id.split("/", 1)[1])
        for obj in directory.objects
        if obj.id.startswith("weight/") and obj.id.split("/", 1)[1].isdigit()
    ]
    return max(indices, default=-1) + 1


def graft_artifacts(
    source: Artifact,
    grafts: list[Graft],
    output: str | Path,
    *,
    max_file_bytes: int = DEFAULT_MAX_FILE_BYTES,
) -> dict:
    """Write ``output``: every object of ``source`` byte for byte plus the grafted components' objects.

    ``source`` keeps its objects, bindings, Uses, components, metadata and payload offsets exactly; the
    appended objects follow them under fresh ``weight/`` ids. Nothing is converted and nothing is modified
    in place.
    """
    path = Path(output)
    report_path = Path(str(path) + ".conversion.json")
    if path.exists() or report_path.exists():
        raise FileExistsError(f"graft output already exists: {path}")
    if not grafts:
        raise ValueError("--graft names at least one component")
    directory = source.directory
    if "text" not in directory.components:
        raise ValueError(f"{source.path}: a vision graft needs the target's text component")
    text = directory.components["text"]["config"]
    components = deepcopy(directory.components)
    bindings = deepcopy(directory.bindings)
    uses = [deepcopy(use) for use in directory.uses]
    specs = _specs_of(directory)
    known = {spec.id for spec in specs}
    first = _next_weight_index(directory)
    copies: list[tuple[Graft, str, str]] = []
    reports = []
    for graft in grafts:
        if graft.component in components:
            raise ValueError(f"{path}: the artifact already has a {graft.component} component")
        graft.check_target(text)
        graft_specs, graft_bindings, graft_uses, graft_copies = graft.place(first)
        first += len(graft_specs)
        resource_specs, resource_copies = graft.resource_specs()
        for spec in (*graft_specs, *resource_specs):
            if spec.id in known:
                raise ValueError(f"{graft.component}: object id {spec.id!r} already exists in the artifact")
            known.add(spec.id)
        if set(graft_bindings) & set(bindings):
            raise ValueError(f"grafted {graft.component}: its parameters are also bound by the artifact")
        specs += graft_specs + resource_specs
        bindings.update(graft_bindings)
        uses += graft_uses
        copies += [(graft, new, old) for new, old in graft_copies + resource_copies]
        components[graft.component] = deepcopy(graft.record)
        reports.append(
            {
                "component": graft.component,
                **graft.provenance(),
                "objects": [
                    {"object": spec.id, "source_object": old, "format": spec.format, "layout": spec.layout,
                     "shape": spec.shape}
                    for spec, (_, old) in zip(graft_specs, graft_copies)
                ],
                "resources": [
                    {"object": spec.id, "source_object": old, "encoding": spec.encoding}
                    for spec, (_, old) in zip(resource_specs, resource_copies)
                ],
            }
        )
    provenance = deepcopy(directory.provenance)
    provenance["grafts"] = {**provenance.get("grafts", {}), **{r["component"]: r for r in reports}}
    with ArtifactWriter(
        path,
        specs,
        components=components,
        bindings=bindings,
        uses=uses,
        metadata=deepcopy(directory.metadata),
        provenance=provenance,
        max_file_bytes=max_file_bytes,
    ) as writer:
        for obj in directory.objects:
            if writer.by_id[obj.id].offset != obj.offset:
                raise ValueError(f"{obj.id}: planned offset differs from the artifact's")
        for obj in directory.objects:
            writer.write_object(obj.id, source.iter_object(obj.id))
        for graft, new, old in copies:
            writer.write_object(new, graft.artifact.iter_object(old))
        artifact_id = writer.artifact_id.hex()
        files = [
            {"path": str(path if i == 0 else path.parent / file.path), "payload_bytes": file.payload_bytes}
            for i, file in enumerate(writer.directory.files)
        ]
        payload_bytes = writer.directory.payload_bytes
    report = {
        "output": str(path),
        "source": {"path": str(source.path), "artifact_id": source.artifact_id.hex()},
        "artifact_id": artifact_id,
        "components": list(components),
        "objects": len(specs),
        "payload_bytes": payload_bytes,
        "files": files,
        "grafts": reports,
    }
    temporary = Path(str(report_path) + ".tmp")
    try:
        with temporary.open("x", encoding="utf-8") as stream:
            json.dump(report, stream, ensure_ascii=False, allow_nan=False, indent=2)
            stream.write("\n")
        temporary.replace(report_path)
    finally:
        temporary.unlink(missing_ok=True)
    return report


def _pairs(items: list[str], option: str) -> list[tuple[str, str]]:
    pairs = []
    for item in items:
        name, separator, value = item.partition("=")
        if not separator or not name or not value:
            raise ValueError(f"{option} expects NAME=VALUE, got {item!r}")
        pairs.append((name, value))
    return pairs


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m tools.convert.graft",
        description="Copy an existing v3 artifact byte for byte and append a grafted component (Gemma 4 vision).",
    )
    parser.add_argument("--into", required=True, type=Path, help="existing artifact to copy")
    parser.add_argument("--graft", action="append", required=True, metavar="COMPONENT=ARTIFACT",
                        help="component to append and the artifact that stores it (repeatable)")
    parser.add_argument("--out", required=True, type=Path, help="new .ninfer path (never overwritten)")
    args = parser.parse_args(argv)
    if args.out.suffix != ".ninfer":
        raise ValueError("--out must end in .ninfer")
    pairs = _pairs(args.graft, "--graft")
    if len({name for name, _ in pairs}) != len(pairs):
        raise ValueError("--graft names a component twice")
    with ExitStack() as stack:
        source = stack.enter_context(Artifact(args.into))
        grafts = [Graft.read(stack.enter_context(Artifact(path)), component) for component, path in pairs]
        report = graft_artifacts(source, grafts, args.out)
    print(json.dumps({key: report[key] for key in ("output", "artifact_id", "components", "objects",
                                                  "payload_bytes")}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
