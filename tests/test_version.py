from pathlib import Path

import tomllib

import neureptrace


def test_package_version_matches_pyproject():
    pyproject = tomllib.loads(Path("pyproject.toml").read_text(encoding="utf-8"))

    assert neureptrace.__version__ == pyproject["tool"]["poetry"]["version"]


def test_citation_version_matches_package():
    import yaml

    citation = yaml.safe_load(Path("CITATION.cff").read_text(encoding="utf-8"))
    assert citation["version"] == neureptrace.__version__
    assert citation["preferred-citation"]["version"] == neureptrace.__version__
