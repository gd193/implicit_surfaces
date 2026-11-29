"""Resolve trusted Python callables and their JSON keyword arguments for CLIs."""
import argparse
from contextlib import contextmanager
import hashlib
import importlib
import importlib.util
import json
from pathlib import Path
import sys


@contextmanager
def resolve(spec):
    """Keep a file factory's sibling imports available during construction."""
    source, separator, name = spec.rpartition(":")
    if not separator or not source or not name:
        raise ValueError(f"expected module:callable or path.py:callable, got {spec!r}")
    path = Path(source).expanduser().resolve() if source.endswith(".py") else None
    if path:
        sys.path.insert(0, str(path.parent))
    try:
        if path is None:
            module = importlib.import_module(source)
        else:
            key = f"_local_factory_{path.stem}_{abs(hash(path))}"
            if key not in sys.modules:
                definition = importlib.util.spec_from_file_location(key, path)
                module = importlib.util.module_from_spec(definition)
                sys.modules[key] = module
                try:
                    definition.loader.exec_module(module)
                except BaseException:
                    del sys.modules[key]
                    raise
            module = sys.modules[key]
        fn = getattr(module, name)
        if not callable(fn):
            raise ValueError(f"{spec} must be callable")
        yield fn
    finally:
        if path:
            sys.path.remove(str(path.parent))


def _object(text):
    try:
        value = json.loads(text)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(str(exc)) from exc
    if not isinstance(value, dict):
        raise argparse.ArgumentTypeError("expected a JSON object")
    return value


def add_factory(parser, role):
    parser.add_argument(f"--{role}", metavar="MODULE:FACTORY",
                        help=f"trusted {role} factory, module:name or path.py:name")
    parser.add_argument(f"--{role}-kwargs", type=_object, metavar="JSON",
                        help=f"keyword arguments for the {role} factory")


def factory_value(args, role, default=None, **inputs):
    spec = getattr(args, role)
    kwargs = getattr(args, role + "_kwargs")
    if spec is None:
        if kwargs is not None or default is None:
            raise ValueError(f"supply --{role} to select a factory")
        return default(**inputs)
    with resolve(spec) as factory:
        return factory(**(kwargs or {}), **inputs)


def check_surface(pair, dim, *queries):
    if not isinstance(pair, (tuple, list)) or len(pair) != 2:
        raise ValueError("a surface factory must return (surface, params)")
    surface, params = pair
    if getattr(surface, "dim", None) != dim:
        raise ValueError(f"expected a {dim}D surface")
    for name in queries:
        if not callable(getattr(surface, name, None)):
            raise ValueError(f"{type(surface).__name__} must provide {name}")
    return surface, params


def geometry_name(args, role, default):
    """Keep cached example output for distinct factory arguments in separate directories."""
    spec = getattr(args, role)
    if spec is None:
        return default
    identity = json.dumps([spec, getattr(args, role + "_kwargs") or {}], sort_keys=True)
    return f"{default}_{spec.rsplit(':', 1)[-1]}_{hashlib.sha256(identity.encode()).hexdigest()[:10]}"
