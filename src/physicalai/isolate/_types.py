# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import hashlib
import json
import os
import re
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import TYPE_CHECKING

from ._accelerator import canonical_accelerator, resolve_accelerator
from ._sources import BundledProject

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping

    # nosemgrep: python.lang.compatibility.python37.python37-compatibility-importlib2 - Runtime requires Python 3.11+.
    from importlib.resources.abc import Traversable
    from pathlib import Path

    from ._environment import PreparedEnvironment, Provider
    from ._sources import ProjectSource
    from ._worker import Worker

_PROFILE_ITEM_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,127}")


@dataclass(frozen=True)
class SyncProfile:
    """Select the locked dependencies and Python version for an environment.

    Attributes:
        python: Python version or interpreter selector passed to ``uv sync``.
        extras: Project extras enabled by this profile, sorted.
        groups: Dependency groups enabled by this profile, sorted.
        no_default_groups: Whether to exclude the project's default dependency groups.
    """

    python: str | None = None
    extras: tuple[str, ...] = ()
    groups: tuple[str, ...] = ()
    no_default_groups: bool = False

    def __post_init__(self) -> None:
        """Sort extras and dependency groups and reject invalid uv selectors.

        Raises:
            TypeError: If a selector collection or flag has the wrong type.
            ValueError: If a selector is malformed or repeated.
        """
        if self.python is not None:
            if not isinstance(self.python, str):
                msg = "The Python selector must be a string."
                raise TypeError(msg)
            python = self.python.strip()
            object.__setattr__(self, "python", python)
            if not python or python.startswith("-"):
                msg = "The Python selector must be a non-empty value that does not start with '-'."
                raise ValueError(msg)
            if not python.isprintable():
                msg = f"The Python selector cannot contain control characters: {python!r}."
                raise ValueError(msg)
        if isinstance(self.extras, str) or isinstance(self.groups, str):
            msg = "Extras and dependency groups must be sequences of names, not strings."
            raise TypeError(msg)
        try:
            extras = tuple(self.extras)
            groups = tuple(self.groups)
        except TypeError as exc:
            msg = "Extras and dependency groups must be iterable sequences of names."
            raise TypeError(msg) from exc
        for values, label in ((extras, "extra"), (groups, "dependency group")):
            for value in values:
                if not isinstance(value, str) or _PROFILE_ITEM_RE.fullmatch(value) is None:
                    msg = f"Invalid {label} name {value!r}."
                    raise ValueError(msg)
            if len(values) != len(set(values)):
                msg = f"A sync profile cannot repeat a {label}."
                raise ValueError(msg)
        # Sorted like identity(), so profiles that select the same extras and groups compare equal,
        # including one rebuilt from a cache marker by list_prepared().
        object.__setattr__(self, "extras", tuple(sorted(extras)))
        object.__setattr__(self, "groups", tuple(sorted(groups)))
        if not isinstance(self.no_default_groups, bool):
            msg = "no_default_groups must be a boolean."
            raise TypeError(msg)

    def identity(self) -> dict[str, object]:
        """Return canonical inputs selected by this profile.

        Returns:
            Python selector, extras, dependency groups, and default-group setting.
        """
        return {
            "python": self.python,
            "extras": sorted(self.extras),
            "groups": sorted(self.groups),
            "no_default_groups": self.no_default_groups,
        }


@dataclass(frozen=True, init=False)
class Environment:
    """A project source with a single :class:`SyncProfile` or per-accelerator profiles.

    Environment declarations intentionally do not bind a worker or entrypoint. Pass an
    entrypoint to :func:`physicalai.isolate.run`, :func:`physicalai.isolate.start`, or
    :class:`physicalai.isolate.Worker` when launching a process.

    Single-profile (concrete cache target)::

        Environment(source=BundledProject(path), profile=SyncProfile(extras=("cpu",)))

    Multi-accelerator declaration (resolved automatically by :func:`prepare`)::

        Environment(
            source=BundledProject(path),
            profiles={"cpu": SyncProfile(extras=("cpu",)), "cuda": SyncProfile(extras=("cu132",))},
            name="default",
            owner="lerobot",
            package="lerobot",
        )

    Attributes:
        source: A project source such as :class:`BundledProject` or :class:`GitProject`.
        profile: Single uv sync profile (mutually exclusive with *profiles*). Defaults to
            an empty :class:`SyncProfile` when neither *profile* nor *profiles* is supplied.
        profiles: Optional mapping from accelerator name (``cpu``, ``cuda``/``cu128``/``cu132``,
            ``xpu``) to :class:`SyncProfile`.
        name: Optional environment name recorded as cache label ``env.name``.
        package: Optional primary distribution installed in the environment (verified against
            ``uv.lock`` by :class:`~physicalai.isolate.Worker`).
        version_spec: Optional PEP 440 version specifier for :attr:`package` (for example
            ``">=0.7,<0.8"``), allowing isolated plugins without host framework dependencies to
            declare supported user-interpreter version ranges.
        owner: Optional owning framework/plugin identifier recorded as cache label ``env.owner``.
        distribution: Optional plugin distribution name recorded as cache label ``env.distribution``.
    """

    source: ProjectSource
    _profile: SyncProfile | None = field(default=None, repr=False)
    profiles: Mapping[str, SyncProfile] | None = field(default=None, hash=False)
    name: str | None = None
    package: str | None = None
    version_spec: str | None = None
    owner: str | None = None
    distribution: str | None = None

    def __init__(
        self,
        source: ProjectSource,
        profile: SyncProfile | None = None,
        *,
        profiles: Mapping[str, SyncProfile] | None = None,
        name: str | None = None,
        package: str | None = None,
        version_spec: str | None = None,
        owner: str | None = None,
        distribution: str | None = None,
    ) -> None:
        """Create an Environment with either a single *profile* or per-accelerator *profiles*.

        Raises:
            TypeError: If *source* or *profile* has an unsupported type.
            ValueError: If both *profile* and *profiles* are set, or a metadata field is invalid.
        """
        required_methods = ("identity", "materialize", "provenance")
        if any(not callable(getattr(source, method, None)) for method in required_methods):
            methods = ", ".join(f"{method}()" for method in required_methods)
            msg = f"Environment source must provide {methods} methods."
            raise TypeError(msg)
        for value, label in ((name, "name"), (owner, "owner"), (distribution, "distribution")):
            if value is not None and (not isinstance(value, str) or _PROFILE_ITEM_RE.fullmatch(value) is None):
                msg = f"Invalid environment {label} {value!r}."
                raise ValueError(msg)
        if version_spec is not None:
            if not isinstance(version_spec, str):
                msg = f"Environment version_spec must be a string, got {type(version_spec).__name__}."
                raise TypeError(msg)
            version_spec = version_spec.strip()
            if not version_spec or any(ord(ch) < 32 for ch in version_spec):  # noqa: PLR2004
                msg = f"Invalid environment version_spec {version_spec!r}."
                raise ValueError(msg)
        if profile is not None and profiles is not None:
            msg = "Specify either profile or profiles on Environment, not both."
            raise ValueError(msg)
        resolved_profile: SyncProfile | None = None
        resolved_profiles: Mapping[str, SyncProfile] | None = None
        if profiles is not None:
            resolved_profiles = _normalize_profiles(name or "default", profiles)
        elif profile is None:
            resolved_profile = SyncProfile()
        elif isinstance(profile, SyncProfile):
            resolved_profile = profile
        else:
            msg = "Environment profile must be a SyncProfile."
            raise TypeError(msg)
        object.__setattr__(self, "source", source)
        object.__setattr__(self, "_profile", resolved_profile)
        object.__setattr__(self, "profiles", resolved_profiles)
        object.__setattr__(self, "name", name)
        object.__setattr__(self, "package", package)
        object.__setattr__(self, "version_spec", version_spec)
        object.__setattr__(self, "owner", owner)
        object.__setattr__(self, "distribution", distribution)

    @property
    def profile(self) -> SyncProfile:
        """Concrete :class:`SyncProfile` for this environment."""
        return self._select_profile_for_identity(None)

    @property
    def accelerators(self) -> tuple[str, ...]:
        """Canonical accelerator profiles supported by this environment (empty for single-profile)."""
        return tuple(self.profiles) if self.profiles is not None else ()

    def resolve(self, accelerator: str = "auto") -> tuple[str | None, Environment]:
        """Resolve a multi-profile environment to ``(accelerator, concrete_environment)``.

        Single-profile environments return ``(None, self)`` unchanged.

        Returns:
            Tuple of the selected canonical accelerator (or ``None``) and a concrete
            single-profile :class:`Environment`.
        """
        if self.profiles is None:
            return None, self
        selected = resolve_accelerator(accelerator, allowed=self.accelerators)
        concrete = Environment(
            source=self.source,
            profile=self.profiles[selected],
            name=self.name,
            package=self.package,
            version_spec=self.version_spec,
            owner=self.owner,
            distribution=self.distribution,
        )
        return selected, concrete

    def for_accelerator(self, accelerator: str = "auto") -> Environment:
        """Return a concrete single-profile :class:`Environment` for *accelerator*."""
        _, concrete = self.resolve(accelerator)
        return concrete

    def identity(self, accelerator: str | None = None) -> dict[str, object]:
        """Return the source and sync-profile inputs that determine the environment.

        Metadata fields (``name``, ``owner``, ``package``, ``distribution``) do not affect
        the cache identity. For an environment with multiple accelerator profiles, pass
        *accelerator* explicitly so ``identity()`` never silently probes host hardware.

        Returns:
            JSON-compatible source identity and sync profile.
        """
        profile = self._select_profile_for_identity(accelerator)
        return {"format": 1, "source": self.source.identity(), "profile": profile.identity()}

    def key(self, accelerator: str | None = None) -> str:
        """Return the SHA-256 cache key for this source and sync profile.

        Args:
            accelerator: Required when this environment declares more than one accelerator
                profile; omitted for single-profile environments.

        Returns:
            A lowercase hexadecimal SHA-256 digest.
        """
        payload = json.dumps(self.identity(accelerator), sort_keys=True, separators=(",", ":")).encode("utf-8")
        return hashlib.sha256(payload).hexdigest()

    def prepare(
        self,
        accelerator: str = "auto",
        *,
        provider: Provider | None = None,
        offline: bool = False,
        labels: Mapping[str, str] | None = None,
    ) -> PreparedEnvironment:
        """Prepare or reuse the cached environment for *accelerator*.

        Returns:
            The prepared environment from :func:`physicalai.isolate.prepare`.
        """
        from ._environment import prepare as isolate_prepare  # noqa: PLC0415

        return isolate_prepare(self, accelerator=accelerator, provider=provider, offline=offline, labels=labels)

    def worker(
        self,
        entrypoint: str | os.PathLike[str] | Traversable,
        handler: str | None = None,
        *,
        accelerator: str = "auto",
        interpreter: str | os.PathLike[str] | None = None,
        project: str | os.PathLike[str] | None = None,
        offline: bool = False,
        env: Mapping[str, str] | None = None,
        extra_env: Mapping[str, str] | None = None,
        cwd: str | os.PathLike[str] | None = None,
        expected_version: str | None = None,
        supported_versions: Callable[[str], bool] | None = None,
        capture_stderr: bool = True,
        log_label: str | None = None,
    ) -> Worker:
        """Prepare this environment (or attach an external interpreter) and start a :class:`Worker`.

        Args:
            entrypoint: Single ``.py`` file or folder resource containing the worker module(s).
            handler: Optional ``module:attr``, ``module``, or ``attr`` target inside *entrypoint*.
            accelerator: Accelerator profile passed to :meth:`prepare` when *interpreter* is ``None``.
            interpreter: Optional user-managed Python executable bypassing ``uv`` preparation.
            project: Optional project checkout forwarded with *interpreter*.
            offline: Forward ``offline=True`` to :meth:`prepare`.
            env: Base environment variables for the worker; defaults to ``os.environ``.
            extra_env: Optional environment variable overrides merged on top of *env*.
            cwd: Optional working directory for the worker.
            expected_version: Optional exact version required for :attr:`package`.
            supported_versions: Optional predicate validating the reported version of :attr:`package`.
            capture_stderr: Pipe worker stderr into Python logging and retain a diagnostic tail.
            log_label: Optional log prefix; defaults to :attr:`owner` or :attr:`name`.

        Returns:
            A started :class:`~physicalai.isolate.Worker` after handshake completion.
        """
        from ._runner import ExternalInterpreter  # noqa: PLC0415
        from ._worker import Worker  # noqa: PLC0415

        target: PreparedEnvironment | ExternalInterpreter
        if interpreter is not None:
            target = ExternalInterpreter(interpreter, project=project)
        else:
            target = self.prepare(accelerator, offline=offline)
        variables = dict(os.environ if env is None else env)
        if extra_env:
            variables.update(extra_env)
        return Worker(
            target,
            entrypoint,
            handler=handler,
            package=self.package,
            expected_version=expected_version,
            supported_versions=supported_versions,
            env=variables,
            cwd=cwd,
            capture_stderr=capture_stderr,
            log_label=log_label or self.owner or self.name,
        )

    def locked_version(self, project: Path | Traversable | None = None) -> str:
        """Read the exact pinned version of :attr:`package` from ``uv.lock``.

        Args:
            project: Materialized project folder (required for non-bundled sources such as
                :class:`GitProject`). Defaults to a bundled project's path.

        Returns:
            The exact locked version string.

        Raises:
            ValueError: If :attr:`package` is not set or the source has no pre-preparation lock.
        """
        from ._environment import locked_version as read_locked_version  # noqa: PLC0415

        if self.package is None:
            msg = f"Environment {self.name or '<unnamed>'!r} does not declare a primary package."
            raise ValueError(msg)
        if project is not None:
            return read_locked_version(project, self.package)
        if isinstance(self.source, BundledProject):
            return read_locked_version(self.source.path, self.package)
        msg = f"Environment {self.name or '<unnamed>'!r}'s lock is available only after preparation; pass project=."
        raise ValueError(msg)

    def _select_profile_for_identity(self, accelerator: str | None) -> SyncProfile:
        if self.profiles is None:
            assert self._profile is not None  # noqa: S101
            return self._profile
        if accelerator is None:
            if len(self.profiles) == 1:
                return next(iter(self.profiles.values()))
            supported = ", ".join(self.accelerators)
            msg = (
                f"Pass accelerator= ({supported}) to compute the identity/key of a multi-profile "
                f"Environment ({self.name or 'unnamed'})."
            )
            raise ValueError(msg)
        selected = resolve_accelerator(accelerator, allowed=self.accelerators)
        return self.profiles[selected]


def _normalize_profiles(name: str, profiles: Mapping[str, SyncProfile]) -> Mapping[str, SyncProfile]:
    if not hasattr(profiles, "items"):
        msg = "Environment profiles must be a mapping from accelerator name to SyncProfile."
        raise TypeError(msg)
    normalized: dict[str, SyncProfile] = {}
    for raw_accel, profile in profiles.items():
        if not isinstance(raw_accel, str):
            msg = f"Accelerator profile name must be a string, got {raw_accel!r}."
            raise TypeError(msg)
        if not isinstance(profile, SyncProfile):
            msg = f"Profile for {raw_accel!r} must be a SyncProfile."
            raise TypeError(msg)
        canonical = canonical_accelerator(raw_accel)
        if canonical in normalized:
            msg = f"Duplicate accelerator profile {canonical!r} in environment {name!r}."
            raise ValueError(msg)
        normalized[canonical] = profile
    if not normalized:
        msg = f"Environment {name!r} must declare at least one accelerator profile."
        raise ValueError(msg)
    return MappingProxyType(normalized)
