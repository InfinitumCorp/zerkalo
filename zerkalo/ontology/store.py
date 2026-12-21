"""File persistence for the Unity Ontology: one JSON store file per registry.

``save_registry`` writes the registry state (objects, links, lineage, schema history, column
policies, the hash-chained audit log) plus a snapshot of the registered schemas to one file,
atomically (temp file + fsync + rename, via ``rundata``), sealed with inf512-v1 when
``INF512_MASTER_KEY`` is set, exactly like run artifacts.

``load_registry`` reads it back into a registry that already has its types registered (by
default a fresh ``seed_zerkalo_ontology()``) and refuses anything it cannot trust: an unknown
format, a checksum mismatch, a broken audit chain, objects that no longer fit the registered
schema, or links whose type or endpoints are missing. Code (handlers, row policies, metric
computations) is never stored; it comes from the registered domain.
"""

from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path
from typing import Any, Callable, Dict, Optional

from zerkalo.ontology.core import OntologyError, OntologyRegistry, SchemaValidationError
from zerkalo.rundata import RunDataError, ensure_dir, read_text, write_artifact

STORE_FORMAT = "zerkalo-ontology-store"
STORE_VERSION = 1
DEFAULT_STORE_NAME = "ontology.json"
_STATE_KEYS = ("objects", "links", "lineage", "audit_log", "schema_history", "column_policies")


class OntologyStoreError(OntologyError):
    """The store file is missing pieces, damaged, tampered with or does not fit the schema."""


def default_store_path(folder) -> Path:
    """Where a runs folder keeps its ontology store (a file, so ingest_runs never treats it as a run)."""
    return Path(folder) / DEFAULT_STORE_NAME


def _canonical(state: Dict[str, Any]) -> str:
    return json.dumps(state, sort_keys=True, separators=(",", ":"))


def _state(registry: OntologyRegistry) -> Dict[str, Any]:
    return {
        "objects": registry.objects,
        "links": registry.links,
        "lineage": registry.lineage.edges,
        "audit_log": registry.audit_log,
        "schema_history": registry.schema_history,
        "column_policies": registry.column_policies,
    }


def _schemas(registry: OntologyRegistry) -> Dict[str, Any]:
    return {
        "object_types": {n: {**ot.schema(), "schema_version": ot.schema_version, "deprecated": ot.deprecated}
                         for n, ot in sorted(registry.object_types.items())},
        "link_types": {n: lt.definition() for n, lt in sorted(registry.link_types.items())},
        "metrics": sorted(registry.metrics),
        "actions": sorted(registry.actions),
    }


def dump_registry(registry: OntologyRegistry) -> str:
    """The store document for ``registry`` as JSON text (what save_registry writes)."""
    bad = registry.verify_audit_chain()
    if bad is not None:
        raise OntologyStoreError(f"Refusing to save: audit log entry {bad} breaks the hash chain.")
    try:
        # Round-trip first: int keys become strings (and sort as strings), as they will on load.
        state = json.loads(json.dumps(_state(registry)))
        body = _canonical(state)
    except (TypeError, ValueError) as exc:
        raise OntologyStoreError(f"Registry state is not JSON-serializable: {exc}") from exc
    doc = {
        "format": STORE_FORMAT,
        "version": STORE_VERSION,
        "schemas": _schemas(registry),
        "checksum": hashlib.sha256(body.encode("utf-8")).hexdigest(),
        "state": state,
    }
    return json.dumps(doc, indent=1, sort_keys=True)


def save_registry(registry: OntologyRegistry, path) -> Path:
    """Atomically write the registry to ``path`` (creating parent folders). Returns the path."""
    path = Path(path)
    text = dump_registry(registry)
    ensure_dir(path.parent)
    write_artifact(path, text)
    return path


def _validate_stored(registry: OntologyRegistry, state: Dict[str, Any]) -> Dict[str, Dict[Any, Dict[str, Any]]]:
    objects: Dict[str, Dict[Any, Dict[str, Any]]] = {}
    if not isinstance(state["objects"], dict):
        raise OntologyStoreError("Store 'objects' must be an object.")
    for type_name, rows in state["objects"].items():
        ot = registry.object_types.get(type_name)
        if ot is None:
            raise OntologyStoreError(f"Store holds objects of unregistered type '{type_name}'.")
        if not isinstance(rows, dict):
            raise OntologyStoreError(f"Store objects of '{type_name}' must be an object.")
        # Stored rows of a type deprecated since still load; new writes stay blocked.
        check = copy.copy(ot)
        check.deprecated = False
        bucket = objects.setdefault(type_name, {})
        for key, row in rows.items():
            try:
                check.validate_instance(row)
            except SchemaValidationError as exc:
                raise OntologyStoreError(f"Stored {type_name} {key!r} does not fit schema v{ot.schema_version}: {exc}") from exc
            pk = row[ot.primary_key]
            if str(pk) != str(key):
                raise OntologyStoreError(f"Stored {type_name} under key {key!r} has primary key {pk!r}.")
            # JSON turns int keys into strings; key rows by their real primary key again.
            bucket[pk] = row
    for type_name in registry.object_types:
        objects.setdefault(type_name, {})

    if not isinstance(state["links"], list):
        raise OntologyStoreError("Store 'links' must be a list.")
    seen_links = set()
    targets_used: set = set()
    sources_used: set = set()
    for i, link in enumerate(state["links"]):
        if not isinstance(link, dict) or set(link) != {"link_type", "source", "target"}:
            raise OntologyStoreError(f"Stored link {i} is malformed.")
        if not isinstance(link["link_type"], str) or not all(
                isinstance(link[k], (str, int)) and not isinstance(link[k], bool) for k in ("source", "target")):
            raise OntologyStoreError(f"Stored link {i} is malformed.")
        lt = registry.link_types.get(link["link_type"])
        if lt is None:
            raise OntologyStoreError(f"Stored link {i} has unregistered type '{link['link_type']}'.")
        if link["source"] not in objects.get(lt.source_type, {}):
            raise OntologyStoreError(f"Stored link {i} ({lt.name}) points from missing {lt.source_type} {link['source']!r}.")
        if link["target"] not in objects.get(lt.target_type, {}):
            raise OntologyStoreError(f"Stored link {i} ({lt.name}) points to missing {lt.target_type} {link['target']!r}.")
        ident = (lt.name, link["source"], link["target"])
        if ident in seen_links:
            raise OntologyStoreError(f"Stored link {i} ({lt.name}) duplicates an earlier link.")
        seen_links.add(ident)
        # Same rules put_link enforces on write: a stored file must not smuggle past them.
        if lt.cardinality in ("one-to-one", "one-to-many"):
            if (lt.name, link["target"]) in targets_used:
                raise OntologyStoreError(f"Stored link {i} breaks {lt.cardinality} link '{lt.name}': {lt.target_type} {link['target']!r} has two sources.")
            targets_used.add((lt.name, link["target"]))
        if lt.cardinality in ("one-to-one", "many-to-one"):
            if (lt.name, link["source"]) in sources_used:
                raise OntologyStoreError(f"Stored link {i} breaks {lt.cardinality} link '{lt.name}': {lt.source_type} {link['source']!r} has two targets.")
            sources_used.add((lt.name, link["source"]))
    return objects


def loads_registry(text: str, registry: Optional[OntologyRegistry] = None) -> OntologyRegistry:
    """Load a store document (JSON text) into ``registry`` (default: a fresh seeded Zerkalo registry).
    Nothing in ``registry`` changes unless the whole document checks out."""
    if registry is None:
        from zerkalo.ontology.domain import seed_zerkalo_ontology
        registry = seed_zerkalo_ontology()
    try:
        doc = json.loads(text)
    except (ValueError, RecursionError) as exc:
        raise OntologyStoreError(f"Store is not valid JSON: {exc}") from exc
    if not isinstance(doc, dict) or doc.get("format") != STORE_FORMAT:
        raise OntologyStoreError("Not a Zerkalo ontology store.")
    if doc.get("version") != STORE_VERSION or isinstance(doc.get("version"), bool):
        raise OntologyStoreError(f"Unsupported store version {doc.get('version')!r} (expected {STORE_VERSION}).")
    state = doc.get("state")
    if not isinstance(state, dict) or any(k not in state for k in _STATE_KEYS):
        raise OntologyStoreError("Store state is incomplete.")
    if hashlib.sha256(_canonical(state).encode("utf-8")).hexdigest() != doc.get("checksum"):
        raise OntologyStoreError("Store checksum mismatch: the file was changed outside the ontology.")

    probe = OntologyRegistry()
    probe.audit_log = state["audit_log"] if isinstance(state["audit_log"], list) else None
    if probe.audit_log is None:
        raise OntologyStoreError("Store 'audit_log' must be a list.")
    if not all(isinstance(e, dict) for e in probe.audit_log):
        raise OntologyStoreError("Store 'audit_log' entries must be objects.")
    bad = probe.verify_audit_chain()
    if bad is not None:
        raise OntologyStoreError(f"Store audit log entry {bad} breaks the hash chain.")

    objects = _validate_stored(registry, state)
    if not isinstance(state["lineage"], list) or not all(isinstance(e, dict) for e in state["lineage"]) or not isinstance(state["schema_history"], dict) \
            or not isinstance(state["column_policies"], dict):
        raise OntologyStoreError("Store lineage/schema_history/column_policies have the wrong shape.")
    for i, edge in enumerate(state["lineage"]):
        if not all(isinstance(edge.get(k), str) for k in ("upstream", "downstream")):
            raise OntologyStoreError(f"Stored lineage edge {i} needs string 'upstream' and 'downstream'.")
        if not isinstance(edge.get("type"), str):
            raise OntologyStoreError(f"Stored lineage edge {i} needs a string 'type'.")
        if edge in state["lineage"][:i]:
            raise OntologyStoreError(f"Stored lineage edge {i} duplicates an earlier edge.")
    for type_name, props in state["column_policies"].items():
        if type_name not in registry.object_types or not isinstance(props, dict):
            raise OntologyStoreError(f"Stored column policies for '{type_name}' are malformed or for an unregistered type.")
        for prop, rule in props.items():
            if prop not in registry.object_types[type_name].properties or not isinstance(rule, dict) \
                    or set(rule) != {"read", "write"} \
                    or not all(v is None or (isinstance(v, list) and all(isinstance(r, str) for r in v)) for v in rule.values()):
                raise OntologyStoreError(f"Stored column policy {type_name}.{prop} is malformed.")
    for type_name, hist in state["schema_history"].items():
        if type_name not in registry.object_types:
            raise OntologyStoreError(f"Stored schema history is for unregistered type '{type_name}'.")
        if not isinstance(hist, list) or not all(isinstance(h, dict) for h in hist):
            raise OntologyStoreError(f"Stored schema history for '{type_name}' must be a list of objects.")
        if not all(isinstance(h.get("schema_version"), int) and not isinstance(h.get("schema_version"), bool) for h in hist):
            raise OntologyStoreError(f"Stored schema history for '{type_name}' needs an integer 'schema_version' in every entry.")
        versions = [h["schema_version"] for h in hist]
        if any(v < 1 for v in versions):
            raise OntologyStoreError(f"Stored schema history for '{type_name}' needs schema_version >= 1.")
        if any(later <= earlier for earlier, later in zip(versions, versions[1:])):
            raise OntologyStoreError(f"Stored schema history for '{type_name}' must have strictly increasing schema_version.")
        if versions and versions[-1] > registry.object_types[type_name].schema_version:
            raise OntologyStoreError(f"Stored schema history for '{type_name}' is ahead of the registered schema v{registry.object_types[type_name].schema_version}.")

        current = registry.object_types[type_name]
        for h in hist:
            if h["schema_version"] == current.schema_version and \
                    {k: v for k, v in h.items() if k != "schema_version"} != json.loads(json.dumps(current.schema())):
                raise OntologyStoreError(f"Stored schema history for '{type_name}' disagrees with the registered schema v{current.schema_version}.")

    registry.objects = objects
    registry.links = state["links"]
    registry.lineage.edges = state["lineage"]
    registry.audit_log = state["audit_log"]
    registry.schema_history = state["schema_history"]
    registry.column_policies = state["column_policies"]
    return registry


def load_registry(path, registry: Optional[OntologyRegistry] = None) -> OntologyRegistry:
    """Read and verify the store at ``path`` (plaintext or inf512-v1) into ``registry``."""
    try:
        text = read_text(Path(path))
    except FileNotFoundError:
        raise
    except (OSError, RunDataError, UnicodeDecodeError) as exc:
        raise OntologyStoreError(f"{path} cannot be read: {exc}") from exc
    return loads_registry(text, registry)


def open_registry(path, factory: Optional[Callable[[], OntologyRegistry]] = None) -> OntologyRegistry:
    """Load the store at ``path`` if it exists, else return a fresh registry from ``factory``."""
    if factory is None:
        from zerkalo.ontology.domain import seed_zerkalo_ontology
        factory = seed_zerkalo_ontology
    registry = factory()
    if Path(path).is_file():
        load_registry(path, registry)
    return registry


__all__ = ["OntologyStoreError", "STORE_FORMAT", "STORE_VERSION", "DEFAULT_STORE_NAME", "default_store_path",
           "dump_registry", "save_registry", "loads_registry", "load_registry", "open_registry"]
