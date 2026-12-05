"""Expert-bank storage recipes for the Gemma 4 26B-A4B routed experts.

A recipe is a small JSON document that names the ``gemma4_expert_rs_k64_v1`` format at layer,
role (gate/up/down) and expert granularity. It is resolved and checked before any checkpoint byte
is read, because the storage contract is narrower than the recipe grammar:

* gate and up are one fused format role (they consume the same activation column and one kernel
  covers both), so a layer's gate and up must resolve to the same format; down is an independent
  role and may differ;
* every expert of one role in a layer must resolve to one format: the bank stores one record per
  expert, so per-expert mixing would need interleaved banks and is out of scope;
* per-layer formats are admitted (the program prepares one dimension-sized workspace and forwards
  each layer's own geometry);
* gate/up admit ``q4_g32_fp16``, ``q4_g64_fp16``, ``q4_g128_fp16``, ``q4_g256_fp16`` and
  ``q5_g64_fp16``; down admits only the fine ``q4_g32_fp16``, ``q4_g64_fp16`` and ``q5_g64_fp16``
  because its logical K is intermediate (704), which a coarse group does not divide.

``recipe_from_route_counts`` is the route-count-driven helper: it promotes the most frequently
routed experts per layer to a higher-precision candidate and then collapses the result to the
loadable unit (the whole layer) unless ``collapse="expert"`` is requested, which deliberately
produces a recipe ``resolve_expert_formats`` will refuse as a mixed role.

Example (uniform Q5)::

    {"schema": "infernix-gemma4-expert-format-recipe/1", "default": "q5_g64_fp16"}

Example (coarse gate/up over a fine down, per layer)::

    {
      "schema": "infernix-gemma4-expert-format-recipe/1",
      "default": "q4_g128_fp16",
      "roles": {"down": "q4_g64_fp16"},
      "layers": {"12": {"format": "q5_g64_fp16", "roles": {"down": "q5_g64_fp16"}}}
    }

A per-expert override or a coarse down is refused with the offending cell named.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Mapping, Sequence

from tools.artifact.formats import get_format
from tools.artifact.layouts import GEMMA4_EXPERT_RS_K64_V1

SCHEMA = "infernix-gemma4-expert-format-recipe/1"
ROLES = ("gate", "up", "down")

# Gate and up share one fused format role in the engine; down is independent. Gate/up admit the
# coarse q4 groups (their K is hidden); down admits only fine groups (its K is intermediate).
GATE_UP_FORMATS = ("q4_g32_fp16", "q4_g64_fp16", "q4_g128_fp16", "q4_g256_fp16", "q5_g64_fp16")
DOWN_FORMATS = ("q4_g32_fp16", "q4_g64_fp16", "q5_g64_fp16")
COARSE_FORMATS = frozenset(("q4_g128_fp16", "q4_g256_fp16"))
ENGINE_EXPERT_FORMATS = GATE_UP_FORMATS
ENGINE_DOWN_EXPERT_FORMATS = DOWN_FORMATS

# formats.py and the native layout agree on the bank's formats.
BANK_FORMATS = frozenset(GEMMA4_EXPERT_RS_K64_V1.formats)


class ExpertFormatRecipeError(ValueError):
    """A recipe is malformed or names a bank the engine cannot load."""


def _mapping(value, where: str) -> Mapping:
    if not isinstance(value, Mapping):
        raise ExpertFormatRecipeError(f"{where} must be a JSON object")
    return value


def _format_name(value, where: str, *, role: str) -> str:
    if not isinstance(value, str):
        raise ExpertFormatRecipeError(f"{where} must be a format name")
    admitted = DOWN_FORMATS if role == "down" else GATE_UP_FORMATS
    if value not in admitted:
        raise ExpertFormatRecipeError(
            f"{where}: {value!r} is not loadable for the {role} role; admitted formats are "
            f"{', '.join(admitted)}"
        )
    if value not in BANK_FORMATS:
        raise ExpertFormatRecipeError(
            f"{where}: {value!r} is not registered by gemma4_expert_rs_k64_v1 "
            f"({', '.join(sorted(BANK_FORMATS))})"
        )
    return value


def _role_map(value, where: str) -> dict[str, str]:
    mapping = _mapping(value, where)
    out: dict[str, str] = {}
    for role, name in mapping.items():
        if role not in ROLES:
            raise ExpertFormatRecipeError(
                f"{where}: unknown role {role!r}; roles are {', '.join(ROLES)}"
            )
        out[role] = _format_name(name, f"{where}.{role}", role=role)
    return out


def _expert_map(value, where: str, *, experts: int | None) -> dict[int, str]:
    mapping = _mapping(value, where)
    out: dict[int, str] = {}
    for key, name in mapping.items():
        try:
            expert = int(key)
        except (TypeError, ValueError):
            raise ExpertFormatRecipeError(f"{where}: expert key {key!r} is not an integer") from None
        if expert < 0:
            raise ExpertFormatRecipeError(f"{where}: expert {expert} is negative")
        if experts is not None and expert >= experts:
            raise ExpertFormatRecipeError(
                f"{where}: expert {expert} is outside [0, {experts})"
            )
        # An expert override applies to gate, up and down, so it must fit the down role too.
        out[expert] = _format_name(name, f"{where}.{key}", role="down")
    return out


@dataclass(frozen=True, slots=True)
class LayerFormat:
    format: str | None = None
    roles: dict[str, str] | None = None
    experts: dict[int, str] | None = None

    def has_overrides(self) -> bool:
        return self.format is not None or bool(self.roles) or bool(self.experts)


@dataclass(frozen=True, slots=True)
class ExpertFormatRecipe:
    default: str = "q4_g64_fp16"
    roles: dict[str, str] | None = None
    experts: dict[int, str] | None = None
    layers: dict[int, LayerFormat] | None = None


def parse_recipe(value, *, layers: int | None = None, experts: int | None = None) -> ExpertFormatRecipe:
    """Validate a decoded recipe document and return its typed form."""
    doc = _mapping(value, "expert format recipe")
    allowed = {"schema", "default", "roles", "experts", "layers"}
    unknown = sorted(set(doc) - allowed)
    if unknown:
        raise ExpertFormatRecipeError(
            f"expert format recipe: unknown keys {unknown}; allowed are {sorted(allowed)}"
        )
    if "schema" in doc and doc["schema"] != SCHEMA:
        raise ExpertFormatRecipeError(
            f"expert format recipe: schema must be {SCHEMA!r}, got {doc['schema']!r}"
        )
    default = _format_name(doc.get("default", "q4_g64_fp16"), "default", role="gate")
    roles = _role_map(doc["roles"], "roles") if "roles" in doc else None
    expert_map = (
        _expert_map(doc["experts"], "experts", experts=experts)
        if "experts" in doc
        else None
    )
    layers_out: dict[int, LayerFormat] = {}
    raw_layers = _mapping(doc["layers"], "layers") if "layers" in doc else {}
    for key, spec in raw_layers.items():
        try:
            layer = int(key)
        except (TypeError, ValueError):
            raise ExpertFormatRecipeError(f"layers: key {key!r} is not an integer") from None
        if layer < 0:
            raise ExpertFormatRecipeError(f"layers: layer {layer} is negative")
        if layers is not None and layer >= layers:
            raise ExpertFormatRecipeError(f"layers: layer {layer} is outside [0, {layers})")
        where = f"layers.{key}"
        if isinstance(spec, str) or isinstance(spec, Mapping):
            if isinstance(spec, str):
                layers_out[layer] = LayerFormat(format=_format_name(spec, where, role="gate"))
                continue
            mapping = _mapping(spec, where)
            unknown = sorted(set(mapping) - {"format", "roles", "experts"})
            if unknown:
                raise ExpertFormatRecipeError(
                    f"{where}: unknown keys {unknown}; allowed are ['experts', 'format', 'roles']"
                )
            layers_out[layer] = LayerFormat(
                format=_format_name(mapping["format"], f"{where}.format", role="gate")
                if "format" in mapping
                else None,
                roles=_role_map(mapping["roles"], f"{where}.roles")
                if "roles" in mapping
                else None,
                experts=_expert_map(mapping["experts"], f"{where}.experts", experts=experts)
                if "experts" in mapping
                else None,
            )
        else:
            raise ExpertFormatRecipeError(f"{where} must be a format name or an object")
    return ExpertFormatRecipe(
        default=default, roles=roles, experts=expert_map, layers=layers_out
    )


def load_recipe(path: Path, *, layers: int | None = None, experts: int | None = None) -> ExpertFormatRecipe:
    try:
        value = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise ExpertFormatRecipeError(f"cannot read expert format recipe {path}: {error}") from None
    return parse_recipe(value, layers=layers, experts=experts)


def _resolution_order(
    layer: int, role: str, expert: int, recipe: ExpertFormatRecipe
) -> list[str]:
    """Most specific first: layer expert, layer role, layer format, global expert, global role."""
    candidates: list[str] = []
    spec = (recipe.layers or {}).get(layer)
    if spec is not None:
        if spec.experts and expert in spec.experts:
            candidates.append(spec.experts[expert])
        if spec.roles and role in spec.roles:
            candidates.append(spec.roles[role])
        if spec.format is not None:
            candidates.append(spec.format)
    if recipe.experts and expert in recipe.experts:
        candidates.append(recipe.experts[expert])
    if recipe.roles and role in recipe.roles:
        candidates.append(recipe.roles[role])
    candidates.append(recipe.default)
    return candidates


def resolve_expert_formats(
    recipe: ExpertFormatRecipe | Mapping,
    *,
    layers: int,
    experts: int,
    hidden: int,
    intermediate: int,
) -> dict[int, dict[str, str]]:
    """Resolve every (layer, role, expert) cell to one gate/up and one down format per layer.

    The engine records gate and up as one fused role (they consume the same activation and one
    kernel covers both) and down as an independent role. Every expert of a role in a layer must
    resolve to one format: per-expert mixing needs interleaved banks and is out of scope, so it is
    refused with the offending cell named. Per-layer and per-role mixes are admitted. The
    dimensions are checked so a typo in a layer/expert index fails here rather than after the
    checkpoint is opened; the byte geometry is the bank contract's job
    (``gemma4_experts.expert_bank_contract``).
    """
    if isinstance(recipe, Mapping):
        recipe = parse_recipe(recipe, layers=layers, experts=experts)
    for name, value in (("layers", layers), ("experts", experts), ("hidden", hidden), ("intermediate", intermediate)):
        if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
            raise ExpertFormatRecipeError(f"{name} must be a positive integer")
    if hidden % 64 or intermediate % 64:
        raise ExpertFormatRecipeError(
            "hidden and intermediate must be divisible by 64 for the 26B expert bank"
        )

    def role_format(layer: int, role: str) -> str:
        formats: dict[str, int] = {}
        for expert in range(experts):
            choice = _resolution_order(layer, role, expert, recipe)[0]
            formats.setdefault(choice, expert)
        if len(formats) > 1:
            detail = ", ".join(
                f"{name} (first at expert {first})" for name, first in sorted(formats.items())
            )
            raise ExpertFormatRecipeError(
                f"layer {layer} role {role}: mixed expert-bank formats {sorted(formats)}; "
                "gemma4_expert_rs_k64_v1 stores one format per role and layer, so per-expert "
                f"mixing is not loadable ({detail})"
            )
        return next(iter(formats))

    resolved: dict[int, dict[str, str]] = {}
    for layer in range(layers):
        gate = role_format(layer, "gate")
        up = role_format(layer, "up")
        if gate != up:
            raise ExpertFormatRecipeError(
                f"layer {layer}: gate resolves to {gate!r} but up to {up!r}; gate and up are one "
                "fused format role in the engine, so they must agree (down may differ)"
            )
        down = role_format(layer, "down")
        if down in COARSE_FORMATS:
            raise ExpertFormatRecipeError(
                f"layer {layer}: down resolves to coarse {down!r}; down_proj's logical K is "
                "intermediate (704 for 26B), which a coarse group does not divide. Use a fine "
                "down format; only the gate/up role may be coarse"
            )
        resolved[layer] = {"gate_up": gate, "down": down}
    return resolved


def recipe_for_uniform_format(
    format: str, *, down_format: str | None = None, layers: int | None = None
) -> dict:
    """A recipe document for one engine-loadable format, optionally pinned per layer."""
    name = _format_name(format, "format", role="gate")
    down = _format_name(down_format, "down_format", role="down") if down_format is not None else name
    doc: dict = {"schema": SCHEMA, "default": name, "roles": {"down": down}}
    if layers is not None:
        if down == name:
            doc["layers"] = {str(layer): name for layer in range(layers)}
        else:
            # A layer format outranks a global role in resolution, so a differing down role must
            # be written per layer as well.
            doc["layers"] = {
                str(layer): {"format": name, "roles": {"down": down}}
                for layer in range(layers)
            }
    return doc


def route_counts_from_artifact(value) -> dict[int, list[int]]:
    """Accept a route-count artifact (``layers: [{layer, counts}]``) or a mapping/sequence."""
    if isinstance(value, Mapping) and "layers" in value:
        raw = value["layers"]
        out: dict[int, list[int]] = {}
        if not isinstance(raw, Sequence):
            raise ExpertFormatRecipeError("route counts: layers must be a list")
        for index, item in enumerate(raw):
            item = _mapping(item, f"route counts.layers[{index}]")
            try:
                layer = int(item["layer"])
                counts = [int(count) for count in item["counts"]]
            except (KeyError, TypeError, ValueError) as error:
                raise ExpertFormatRecipeError(
                    f"route counts.layers[{index}]: expected layer and counts ({error})"
                ) from None
            out[layer] = counts
        return out
    if isinstance(value, Mapping):
        return {int(layer): [int(count) for count in counts] for layer, counts in value.items()}
    if isinstance(value, Sequence):
        return {layer: [int(count) for count in counts] for layer, counts in enumerate(value)}
    raise ExpertFormatRecipeError("route counts must be a mapping, a sequence or a route artifact")


def _precision(format: str) -> tuple[int, int]:
    spec = get_format(format)
    bits = getattr(spec, "bits", None)
    group = getattr(spec, "group_size", None)
    if bits is None or group is None:
        raise ExpertFormatRecipeError(f"{format!r}: not a grouped integer format")
    return bits, -group


def recipe_from_route_counts(
    counts,
    *,
    base: str = "q4_g64_fp16",
    promoted: str = "q5_g64_fp16",
    top_experts: int = 32,
    min_share: float | None = None,
    collapse: str = "layer",
) -> dict:
    """Promote each layer's most frequently routed experts to a higher-precision format.

    ``counts`` is a route-count artifact, a ``{layer: [count per expert]}`` mapping or a sequence
    of per-layer lists. Per layer the ``top_experts`` most-routed experts are selected (every
    layer's counts are independent; ties break to the lower expert id). If ``min_share`` is set,
    the layer is promoted only when those experts carry at least that fraction of the layer's
    routed slots.

    ``collapse="layer"`` (the default) emits a legal recipe: a layer containing any selected
    expert uses ``promoted`` for its whole bank. ``collapse="expert"`` emits the per-expert intent,
    which ``resolve_expert_formats`` refuses because the bank has one format per layer.
    """
    base = _format_name(base, "base", role="down")
    promoted = _format_name(promoted, "promoted", role="down")
    if _precision(promoted) < _precision(base):
        raise ExpertFormatRecipeError(
            f"promoted format {promoted} is not higher precision than base {base}"
        )
    if collapse not in ("layer", "expert"):
        raise ExpertFormatRecipeError("collapse must be 'layer' or 'expert'")
    if isinstance(top_experts, bool) or not isinstance(top_experts, int) or top_experts <= 0:
        raise ExpertFormatRecipeError("top_experts must be a positive integer")
    if min_share is not None and not (0.0 <= float(min_share) <= 1.0):
        raise ExpertFormatRecipeError("min_share must be in [0, 1]")

    per_layer = route_counts_from_artifact(counts)
    if not per_layer:
        raise ExpertFormatRecipeError("route counts are empty")
    widths = {len(values) for values in per_layer.values()}
    if len(widths) != 1:
        raise ExpertFormatRecipeError("every route-count layer must have the same expert count")
    experts = widths.pop()
    if experts <= 0:
        raise ExpertFormatRecipeError("route-count expert width must be positive")
    if top_experts > experts:
        raise ExpertFormatRecipeError(
            f"top_experts={top_experts} exceeds the route-count expert width {experts}"
        )

    layers: dict[str, object] = {}
    for layer in sorted(per_layer):
        values = per_layer[layer]
        if any(value < 0 for value in values):
            raise ExpertFormatRecipeError(f"layer {layer}: route counts must be nonnegative")
        total = sum(values)
        order = sorted(range(experts), key=lambda expert: (-values[expert], expert))
        selected = [expert for expert in order[:top_experts] if values[expert] > 0]
        share = (sum(values[expert] for expert in selected) / total) if total else 0.0
        if not selected or (min_share is not None and share < float(min_share)):
            continue
        if collapse == "layer":
            layers[str(layer)] = promoted
        else:
            layers[str(layer)] = {
                "format": base,
                "experts": {str(expert): promoted for expert in selected},
            }
    doc = {"schema": SCHEMA, "default": base}
    if layers:
        doc["layers"] = layers
    return doc


def recipe_receipt(recipe: ExpertFormatRecipe, resolved: Mapping[int, Mapping[str, str]]) -> dict:
    """Compact provenance for a build's provenance block."""
    return {
        "schema": SCHEMA,
        "default": recipe.default,
        "roles": dict(recipe.roles or {}),
        "experts": {str(expert): name for expert, name in sorted((recipe.experts or {}).items())},
        "layers": {
            str(layer): {
                "format": spec.format,
                "roles": dict(spec.roles or {}),
                "experts": {
                    str(expert): name for expert, name in sorted((spec.experts or {}).items())
                },
            }
            for layer, spec in sorted((recipe.layers or {}).items())
        },
        "resolved": {
            str(layer): {"gate_up": roles["gate_up"], "down": roles["down"]}
            for layer, roles in sorted(resolved.items())
        },
        "engine_expert_formats": list(GATE_UP_FORMATS),
        "engine_down_expert_formats": list(DOWN_FORMATS),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    uniform = sub.add_parser("uniform", help="write a recipe for one engine-loadable format")
    uniform.add_argument("--format", required=True, choices=GATE_UP_FORMATS)
    uniform.add_argument("--down-format", default=None, choices=DOWN_FORMATS)
    uniform.add_argument("--layers", type=int, default=None)
    uniform.add_argument("--out", type=Path, required=True)
    promote = sub.add_parser("promote", help="route-count-driven promotion helper")
    promote.add_argument("--route-counts", type=Path, required=True)
    promote.add_argument("--out", type=Path, required=True)
    promote.add_argument("--base", default="q4_g64_fp16", choices=DOWN_FORMATS)
    promote.add_argument("--promoted", default="q5_g64_fp16", choices=DOWN_FORMATS)
    promote.add_argument("--top-experts", type=int, default=32)
    promote.add_argument("--min-share", type=float, default=None)
    promote.add_argument("--collapse", choices=("layer", "expert"), default="layer")
    check = sub.add_parser("check", help="resolve a recipe and print the per-layer formats")
    check.add_argument("recipe", type=Path)
    check.add_argument("--layers", type=int, required=True)
    check.add_argument("--experts", type=int, required=True)
    check.add_argument("--hidden", type=int, required=True)
    check.add_argument("--intermediate", type=int, required=True)
    args = parser.parse_args(argv)

    if args.command == "uniform":
        doc = recipe_for_uniform_format(
            args.format, down_format=args.down_format, layers=args.layers
        )
    elif args.command == "promote":
        value = json.loads(args.route_counts.read_text(encoding="utf-8"))
        doc = recipe_from_route_counts(
            value,
            base=args.base,
            promoted=args.promoted,
            top_experts=args.top_experts,
            min_share=args.min_share,
            collapse=args.collapse,
        )
    elif args.command == "check":
        recipe = load_recipe(
            args.recipe, layers=args.layers, experts=args.experts
        )
        resolved = resolve_expert_formats(
            recipe,
            layers=args.layers,
            experts=args.experts,
            hidden=args.hidden,
            intermediate=args.intermediate,
        )
        print(json.dumps(recipe_receipt(recipe, resolved), indent=2))
        return 0
    else:  # pragma: no cover - argparse enforces the choices
        raise AssertionError(args.command)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(doc, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(doc, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
