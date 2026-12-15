"""Component registry with backend slots.

Every PQE component (predictor, quantizer, traversal, bound policy, state codec,
entropy coder, lossless backend, transform) registers under ``(kind, name)``
with a pydantic config model. Implementations register per backend: the
``reference`` (NumPy) backend is required; ``numba`` or ``cpp`` backends may be
added later under the same name and config, and must produce bit-identical
output (enforced by conformance tests), which is why the backend is not part
of the config hash.

A component *spec* is a mapping ``{"type": <name>, **params}``. Resolving a spec
fills in every default and adds ``schema_version``, so two specs that differ
only in how they were written resolve (and hash) identically.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, ClassVar, Mapping, TypeVar

from pydantic import BaseModel, ConfigDict

REFERENCE = "reference"

KINDS = (
    "predictor",
    "quantizer",
    "traversal",
    "bound_policy",
    "state_codec",
    "coder",
    "lossless",
    "transform",
)


class ComponentConfig(BaseModel):
    """Base class for component hyperparameters.

    Frozen, rejects unknown keys. Bump ``schema_version`` whenever a field is
    renamed or its meaning changes, so old hashes cannot collide with new meanings.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")
    schema_version: ClassVar[int] = 1


class EmptyConfig(ComponentConfig):
    pass


@dataclass
class _Entry:
    config_model: type[ComponentConfig]
    impls: dict[str, type] = field(default_factory=dict)


_REGISTRY: dict[str, dict[str, _Entry]] = {k: {} for k in KINDS}

T = TypeVar("T", bound=type)


def register(
    kind: str, name: str, *, config: type[ComponentConfig] | None = None, backend: str = REFERENCE
) -> Callable[[T], T]:
    """Class decorator. The class is constructed as ``cls(cfg)``.

    The reference backend defines the config model (``config=`` or the class
    attribute ``Config``); other backends reuse it.
    """
    if kind not in _REGISTRY:
        raise ValueError(f"unknown component kind {kind!r}; expected one of {KINDS}")

    def deco(cls: T) -> T:
        entries = _REGISTRY[kind]
        model = config or getattr(cls, "Config", None)
        if backend == REFERENCE:
            if model is None:
                model = EmptyConfig
            if name in entries and REFERENCE in entries[name].impls:
                raise ValueError(f"{kind}/{name} already registered")
            entry = entries.setdefault(name, _Entry(config_model=model))
            entry.config_model = model
        else:
            if name not in entries:
                raise ValueError(f"register the reference backend of {kind}/{name} first")
            entry = entries[name]
        if backend in entry.impls:
            raise ValueError(f"{kind}/{name} backend {backend!r} already registered")
        entry.impls[backend] = cls
        cls.registry_kind = kind  # type: ignore[attr-defined]
        cls.registry_name = name  # type: ignore[attr-defined]
        return cls

    return deco


def names(kind: str) -> list[str]:
    _ensure_builtin()
    return sorted(_REGISTRY[kind])


def backends(kind: str, name: str) -> list[str]:
    _ensure_builtin()
    return sorted(_entry(kind, name).impls)


def config_model(kind: str, name: str) -> type[ComponentConfig]:
    _ensure_builtin()
    return _entry(kind, name).config_model


def _entry(kind: str, name: str) -> _Entry:
    try:
        return _REGISTRY[kind][name]
    except KeyError:
        raise KeyError(f"no {kind} named {name!r}; known: {sorted(_REGISTRY.get(kind, {}))}") from None


def _split_spec(spec: Mapping[str, Any] | str) -> tuple[str, dict[str, Any]]:
    if isinstance(spec, str):
        return spec, {}
    params = dict(spec)
    try:
        name = params.pop("type")
    except KeyError:
        raise ValueError(f"component spec needs a 'type' key: {spec!r}") from None
    params.pop("schema_version", None)  # resolved specs may be fed back in
    return name, params


def parse(kind: str, spec: Mapping[str, Any] | str) -> tuple[str, ComponentConfig]:
    """Validate a spec into (name, config instance)."""
    _ensure_builtin()
    name, params = _split_spec(spec)
    model = _entry(kind, name).config_model
    if isinstance(spec, Mapping) and "schema_version" in spec and spec["schema_version"] != model.schema_version:
        raise ValueError(
            f"{kind}/{name}: spec has schema_version {spec['schema_version']}, "
            f"code has {model.schema_version}"
        )
    return name, model.model_validate(params)


def resolve(kind: str, spec: Mapping[str, Any] | str) -> dict[str, Any]:
    """Fully resolved spec: type, schema_version and every parameter with defaults."""
    name, cfg = parse(kind, spec)
    return {"type": name, "schema_version": type(cfg).schema_version, **cfg.model_dump(mode="python")}


def build(kind: str, spec: Mapping[str, Any] | str, backend: str = REFERENCE) -> Any:
    """Instantiate a component. Falls back to the reference backend when the
    requested backend has no implementation of this component."""
    name, cfg = parse(kind, spec)
    impls = _entry(kind, name).impls
    cls = impls.get(backend) or impls[REFERENCE]
    obj = cls(cfg)
    obj.backend = backend if backend in impls else REFERENCE
    return obj


class Component:
    """Optional mixin giving components a uniform ``cfg`` attribute and ``spec()``."""

    Config: ClassVar[type[ComponentConfig]] = EmptyConfig
    registry_kind: ClassVar[str]
    registry_name: ClassVar[str]
    backend: str = REFERENCE

    def __init__(self, cfg: ComponentConfig | None = None) -> None:
        self.cfg = cfg if cfg is not None else self.Config()

    def spec(self) -> dict[str, Any]:
        return {
            "type": self.registry_name,
            "schema_version": type(self.cfg).schema_version,
            **self.cfg.model_dump(mode="python"),
        }


_BUILTIN_LOADED = False


def _ensure_builtin() -> None:
    """Import the built-in component modules so their decorators run."""
    global _BUILTIN_LOADED
    if _BUILTIN_LOADED:
        return
    _BUILTIN_LOADED = True
    import fpcbench.pqe  # noqa: F401
