from pathlib import Path

import mechatlas


ROOT = Path(__file__).resolve().parents[1]


def test_project_uses_one_namespace() -> None:
    source_root = ROOT / "src"
    packages = sorted(
        path.name
        for path in source_root.iterdir()
        if path.is_dir() and (path / "__init__.py").exists()
    )
    assert packages == ["mechatlas"]


def test_public_method_name_is_canonical() -> None:
    assert mechatlas.MechAtlas.__name__ == "MechAtlas"
