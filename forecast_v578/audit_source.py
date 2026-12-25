"""Allowlisted source-only audit. No forecast values, targets or scoring."""
from __future__ import annotations

import ast
import calendar
from datetime import datetime, timedelta, timezone
import hashlib
import json
import math
from pathlib import Path
import re
from urllib.request import Request, urlopen

from .units import demonstrate

PROJECT = "pabloitu/csep-experiments"
CONFIG = "6577c3c99505da0151da766608d37c01baeece57"
EARLY = "7b6088cdc8178ef141183087c64e7ce3e8b288f9"
DERIVED = "3a95491cceede8cf214fca5bb2dc48c780daece9"
FLOATCSEP = {
    "061": "943a28422b774cfd035920a26e7a238fd4bc4a7e",
    "062": "1f5e52b7a5b589710431336152fba8613cea1c61",
}
PYCSEP = "bd727aa37c3260431445bf7d98fbc2a96a8b1cd1"
RAW = "https://raw.githubusercontent.com"
API = f"https://api.github.com/repos/{PROJECT}/git"
MODEL_BLOB = "e9a1dcd995983bdf89364e65e1bf325c23bf40df"
SOURCES = {
    "config.yml": (f"{RAW}/{PROJECT}/{CONFIG}/california-td/config.yml", "6363846bb94e602253ed1e8f5a98d73acb6352579f911225e55c4f48fceba392"),
    "models.yml": (f"{RAW}/{PROJECT}/{CONFIG}/california-td/models.yml", "6f65fdf6685e0a5d28b783b7f5e03d74ca983fb28bf00cf6c8c1490719a8b733"),
    "early_models.yml": (f"{RAW}/{PROJECT}/{EARLY}/california-td/models.yml", "6f65fdf6685e0a5d28b783b7f5e03d74ca983fb28bf00cf6c8c1490719a8b733"),
    "convert.py": (f"{RAW}/{PROJECT}/{CONFIG}/california-td/convert.py", "19341dd31342b75ea801731dfb653ed563daa9080111c9728b0bc4e6dd2d37b2"),
    "forecasts.py": (f"{RAW}/cseptesting/pycsep/{PYCSEP}/csep/core/forecasts.py", "9fa4eb09af0d073acf1c7adf77d84ea61dd78fa8f90032309afaa0696a8ca903"),
    "time_utils.py": (f"{RAW}/cseptesting/pycsep/{PYCSEP}/csep/utils/time_utils.py", "e532927c99961a5e2977eca8ac628deb3329d2d80b9c71fc416d122dce6de475"),
}
COMMON = {
    "model.py": ("model.py", "165ab1256fb632d831312122c1443ce238e9b8b9a7b6d2cc0dd53bc122b8b6a1"),
    "repositories.py": ("infrastructure/repositories.py", "60a73c98eaf46e1634e8263cbaeb4f9e21bb618fbfc51c565279772680185bdf"),
    "helpers.py": ("utils/helpers.py", "482e5e8105be77cd32ba5b6b9ffa5437a661653bf88040c38820562916e84834"),
    "experiment.py": ("experiment.py", "1bf21e020353f1890175615ee779202d85fd5d1b948345f208b3d518db505911"),
}
EXPORT = {
    "061": "f90b1ce945878585723be44eef49f51e584913cff96da09f65b08e034257eca1",
    "062": "a83cb0fb8d7bbf25a1e9f4f6f01c9b3b709c671011ad95b4c2e904f1e8e281a3",
}
for version, commit in FLOATCSEP.items():
    for name, (path, digest) in COMMON.items():
        SOURCES[f"{version}_{name}"] = (f"{RAW}/cseptesting/floatcsep/{commit}/floatcsep/{path}", digest)
    SOURCES[f"{version}_postprocess_web_export.py"] = (
        f"{RAW}/cseptesting/floatcsep/{commit}/floatcsep/postprocess/web_export.py", EXPORT[version]
    )


def sha256(body):
    return hashlib.sha256(body).hexdigest()


def git_blob(body):
    return hashlib.sha1(b"blob " + str(len(body)).encode() + b"\0" + body).hexdigest()


def checked_sha(value):
    if not isinstance(value, str) or not re.fullmatch(r"[a-f0-9]{40}", value):
        raise ValueError("invalid Git object name")
    return value


def _fetch(url, cache, name, collect, ledger, expected=None):
    """Only invoked with fixed allowlist or verified parent-tree objects."""
    path = cache / name
    row = {"name": name, "url": url}
    try:
        if collect:
            req = Request(url, headers={"User-Agent": "earthquake-v578-provenance-audit", "Accept": "application/json" if url.startswith(API) else "text/plain"})
            with urlopen(req, timeout=30) as res:
                if res.geturl() != url:
                    raise ValueError("unexpected source redirect")
                body = res.read(2_000_001)
                row["http_status"] = res.status
            if len(body) > 2_000_000:
                raise ValueError("source object too large")
            path.write_bytes(body)
        else:
            body = path.read_bytes()
        row.update(size=len(body), sha256=sha256(body))
        if expected is not None and row["sha256"] != expected:
            raise ValueError("source SHA-256 mismatch")
        row["status"] = "ok"
        return body
    except Exception as exc:
        row.update(status="blocked", error=str(exc))
        raise
    finally:
        ledger.append(row)


def _tree_entry(tree, name, kind=None):
    entries = [entry for entry in tree["tree"] if entry["path"] == name]
    if tree.get("truncated", False) or len(entries) > 1:
        raise ValueError("incomplete or ambiguous Git tree")
    if not entries:
        return None
    entry = entries[0]
    if kind is not None and entry["type"] != kind:
        raise ValueError(f"unexpected Git object type for {name}")
    return checked_sha(entry["sha"])


def audit_git(cache, collect, ledger):
    """No recursive trees, no commit diffs or target object contents."""
    out = {}
    for label, commit in (("early", EARLY), ("config", CONFIG), ("derived", DERIVED)):
        doc = json.loads(_fetch(f"{API}/commits/{commit}", cache, f"{label}_commit.json", collect, ledger))
        if doc["sha"] != commit:
            raise ValueError("commit identity mismatch")
        root = checked_sha(doc["tree"]["sha"])
        tree = json.loads(_fetch(f"{API}/trees/{root}", cache, f"{label}_root.json", collect, ledger))
        if tree["sha"] != root:
            raise ValueError("root tree identity mismatch")
        directory = _tree_entry(tree, "california-td", "tree")
        if directory is None:
            raise ValueError("California source directory absent")
        subtree = json.loads(_fetch(f"{API}/trees/{directory}", cache, f"{label}_california_tree.json", collect, ledger))
        if subtree["sha"] != directory:
            raise ValueError("California tree identity mismatch")
        out[label] = {
            "commit": commit, "root_tree": root, "california_tree": directory,
            "models_yml_blob": _tree_entry(subtree, "models.yml", "blob"),
            "config_yml_blob": _tree_entry(subtree, "config.yml", "blob"),
        }
    if any(out[label]["models_yml_blob"] != MODEL_BLOB for label in ("early", "config")):
        raise ValueError("source models.yml Git identity changed")
    return out


def _literal_ast(source):
    return ast.dump(ast.parse(source), include_attributes=False)


def _find_exact(tree, source):
    wanted = _literal_ast(source)
    for node in ast.walk(tree):
        if isinstance(node, ast.stmt):
            actual = ast.dump(ast.Module(body=[node], type_ignores=[]), include_attributes=False)
            if actual == wanted:
                return node
    raise ValueError(f"required exact source statement absent: {source}")


def _class_method(tree, cls, method):
    defs = [node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == cls]
    if len(defs) != 1:
        raise ValueError(f"class missing/ambiguous: {cls}")
    return _function(defs[0], method)


def _function(tree, method):
    defs = [node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == method]
    if len(defs) != 1:
        raise ValueError(f"function missing/ambiguous: {method}")
    return defs[0]


def _checked_expr(tree, statement):
    """Evaluate only an expression identical to a locally written allowlist."""
    node = _find_exact(tree, statement)
    return compile(ast.Expression(body=node.value), "<checked synthetic expression>", "eval")


def _decimal_year(day):
    """Local arithmetic equivalent at midnight; no fetched function executed."""
    return day.year + (sum(calendar.monthrange(day.year, i)[1] for i in range(1, day.month)) + day.day - 1) / (366.0 if calendar.isleap(day.year) else 365.0)


def _synthetic_scale(loader):
    horizon = _checked_expr(loader, "time_horizon = decimal_year(end_date) - decimal_year(start_date)")
    scale = _checked_expr(loader, "scale = time_horizon / fc_unit if fc_unit else 1.0")
    values, identity = [], []
    for i in range(90):
        start = datetime(2017, 1, 1) + timedelta(days=i)
        safe = {"__builtins__": {}, "decimal_year": _decimal_year, "start_date": start, "end_date": start + timedelta(days=1)}
        safe["time_horizon"] = eval(horizon, safe)
        values.append(eval(scale, dict(safe, fc_unit=1)))
        identity.append(eval(scale, dict(safe, fc_unit=None)))
    error = max(abs(v - 1/365) for v in values)
    if error > 5e-13 or set(identity) != {1.0}:
        raise ValueError("synthetic scaling did not match expected daily factors")
    return {"windows": len(values), "unit_1_min": min(values), "unit_1_max": max(values),
            "max_abs_error_vs_1_over_365": error, "unit_none_identity": True}


def verify_sources(bodies):
    """Verify byte-pinned inputs and exact statements in both source versions."""
    for name, (_, expected) in SOURCES.items():
        if sha256(bodies[name]) != expected:
            raise ValueError(f"unverified source: {name}")
    if any(git_blob(bodies[name]) != MODEL_BLOB for name in ("models.yml", "early_models.yml")):
        raise ValueError("models.yml blob mismatch")
    config = bodies["config.yml"].decode()
    model = bodies["models.yml"].decode()
    config_expected = ["floatcsep_version: v0.6.1", "pycsep_version: v0.8.2", "start_date: 2017-01-01T00:00:00", "end_date: 2017-04-01T00:00:00", "horizon: 1days", "model_config: models.yml"]
    if any(line not in config for line in config_expected):
        raise ValueError("source configuration mismatch")
    if "- ETAS_DR:\n    path: models/ETAS_DR\n    class: td\n    forecast_type: gridded\n    fmt: dat\n    forecast_unit: 1\n" not in model:
        raise ValueError("source ETAS_DR unit absent")
    converter = ast.parse(bodies["convert.py"])
    _find_exact(converter, 'np.savetxt(fn, f[y][m][key][:], fmt="%.2f %.2f %.2f %.2f %.1f %.1f %.2f %.2f %.6e %d")')
    pycsep = ast.parse(bodies["forecasts.py"])
    _find_exact(pycsep, "return self._data * self._scale")
    _find_exact(pycsep, "self._scale = val")
    time_utils = _function(ast.parse(bodies["time_utils.py"]), "decimal_year")
    _find_exact(time_utils, "num_days_per_year = 365.0")
    _find_exact(time_utils, "num_days_per_year = 366.0")
    _find_exact(time_utils, "num_days = sum([calendar.monthrange(test_date.year, i)[1] for i in range(1, test_date.month)])")
    _find_exact(time_utils, "dec_year = test_date.year + (num_days + (test_date.day - 1) + test_date.hour / hours_per_day + test_date.minute / mins_per_day + (test_date.second + test_date.microsecond * 1e-06) / secs_per_day) / num_days_per_year")
    results = {}
    for version in FLOATCSEP:
        models = ast.parse(bodies[f"{version}_model.py"])
        repo = ast.parse(bodies[f"{version}_repositories.py"])
        experiment = ast.parse(bodies[f"{version}_experiment.py"])
        exp = _class_method(experiment, "Experiment", "set_models")
        _find_exact(exp, "config_dict = yaml.load(file_, NoAliasLoader)")
        _find_exact(exp, "model_i = {name_: {**element[name_], 'model_path': path_, 'workdir': self.registry.workdir}}")
        _find_exact(exp, "models.append(Model.factory(model_i))")
        _find_exact(_class_method(models, "Model", "factory"), "return TimeDependentModel.from_dict(model_cfg)")
        _find_exact(_class_method(models, "Model", "from_dict"), "model = cls(name=name, **record[name], **kwargs)")
        _find_exact(_class_method(models, "Model", "__init__"), "self.__dict__.update(**kwargs)")
        td_init = _class_method(models, "TimeDependentModel", "__init__")
        _find_exact(td_init, "super().__init__(name, **kwargs)")
        _find_exact(td_init, "self.repository = ForecastRepository.factory(self.registry, model_class=self.__class__.__name__, **kwargs)")
        _find_exact(_class_method(models, "TimeDependentModel", "get_forecast"), "fc = self.repository.load_forecast(tstring, name=self.name, region=region, forecast_unit=self.__dict__.get('forecast_unit'))")
        _find_exact(_class_method(repo, "ForecastRepository", "factory"), "return GriddedForecastRepository(registry, **kwargs)")
        _find_exact(_class_method(repo, "GriddedForecastRepository", "load_forecast"), "return self._get_or_load_forecast(tstring, name, forecast_unit)")
        _find_exact(_class_method(repo, "GriddedForecastRepository", "_get_or_load_forecast"), "return self._load_single_forecast(tstring, forecast_unit, name)")
        loader = _class_method(repo, "GriddedForecastRepository", "_load_single_forecast")
        _find_exact(loader, "forecast_ = forecast_.scale(scale)")
        helpers = ast.parse(bodies[f"{version}_helpers.py"])
        _find_exact(_function(helpers, "str2timewindow"), "return datetime.fromisoformat(s)")
        exporter = ast.parse(bodies[f"{version}_postprocess_web_export.py"])
        export = _function(exporter, "export_forecasts")
        _find_exact(export, "rates, fregion, mags = _read_rates(model.get_forecast(tstr, region=region))")
        reader = _function(exporter, "_read_rates")
        _find_exact(reader, "rates = np.asarray(fc.data, dtype=float)")
        _find_exact(reader, "rates = np.where(np.isfinite(rates), rates, 0.0)")
        _find_exact(_function(exporter, "_round"), "return np.round(np.asarray(arr, dtype=float), nd).tolist()")
        encode = _function(exporter, "_encode_rates")
        if version == "061":
            _find_exact(encode, "cum = np.cumsum(rates[:, ::-1], axis=1)[:, ::-1]")
            if "_round(cum.sum(axis=0), 4)" not in ast.unparse(encode):
                raise ValueError("v0.6.1 cumulative totals marker absent")
        else:
            _find_exact(encode, "totals = _round(np.cumsum(rates[:, ::-1], axis=1)[:, ::-1].sum(axis=0), 4)")
        results[version] = _synthetic_scale(loader)
        results[version]["source_chain_verified"] = True
    return {"public_config_forecast_unit": 1, "public_config_version": "v0.6.1", 
            "converter_direct_copy_with_decimal_rounding": True, "versions": results,
            "warning": "Conditional source semantics only: no pinned runtime invocation, actual HDF5 or artifact values checked."}


def run(cache, collect=False):
    if collect:
        cache.mkdir(parents=True, exist_ok=True)
    ledger, bodies, errors = [], {}, []
    for name, (url, digest) in SOURCES.items():
        try:
            bodies[name] = _fetch(url, cache, name, collect, ledger, digest)
        except Exception as exc:
            errors.append(f"{name}: {exc}")
    report = {"status": "blocked", "assessment_score": None, "actual_artifact_transform_authenticated": False,
              "source_access": ledger, "errors": errors, "synthetic": demonstrate(),
              "required_evidence": ["original time-window HDF5 rate values or authenticated equivalent", "realized runtime model configuration and library versions", "generation log linking archived inputs to derived headers"]}
    if not errors:
        try:
            report["source_chain"] = verify_sources(bodies)
        except Exception as exc:
            errors.append(f"source chain: {exc}")
    try:
        report["git_metadata"] = audit_git(cache, collect, ledger)
    except Exception as exc:
        errors.append(f"Git identity: {exc}")
    if not errors:
        report["status"] = "conditional_source_chain_verified_actual_artifact_blocked"
    return report


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--collect", action="store_true")
    args = parser.parse_args()
    result = run(args.cache, args.collect)
    args.output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    print(result["status"])
