import os

import pytest

from bundle_svgs import svg_datas


def test_svg_under_bundled_directory_is_not_duplicated(tmp_path, monkeypatch):
    assets = tmp_path / "assets"
    assets.mkdir()
    (assets / "upload.svg").write_bytes(b"<svg></svg>")
    monkeypatch.chdir(tmp_path)

    datas = svg_datas([("assets", "assets")])

    assert datas == [("assets", "assets")]


def test_svg_outside_bundled_directory_is_added(tmp_path, monkeypatch):
    assets = tmp_path / "assets"
    assets.mkdir()
    (assets / "upload.svg").write_bytes(b"<svg></svg>")
    icons = tmp_path / "icons"
    icons.mkdir()
    (icons / "other.svg").write_bytes(b"<svg xmlns='http://www.w3.org/2000/svg'></svg>")
    monkeypatch.chdir(tmp_path)

    datas = svg_datas([("assets", "assets")])

    assert (os.path.join("icons", "other.svg"), "icons") in datas


def test_svg_in_repo_root_is_added(tmp_path, monkeypatch):
    (tmp_path / "mark.svg").write_bytes(b"<svg></svg>")
    monkeypatch.chdir(tmp_path)

    datas = svg_datas([])

    assert datas == [("mark.svg", ".")]


def test_lfs_pointer_is_rejected(tmp_path, monkeypatch):
    assets = tmp_path / "assets"
    assets.mkdir()
    (assets / "upload.svg").write_bytes(
        b"version https://git-lfs.github.com/spec/v1\noid sha256:abc\n"
    )
    monkeypatch.chdir(tmp_path)

    with pytest.raises(SystemExit, match="Git LFS pointer"):
        svg_datas([("assets", "assets")])


def test_missing_svg_is_rejected(tmp_path, monkeypatch):
    (tmp_path / "assets").mkdir()
    monkeypatch.chdir(tmp_path)

    with pytest.raises(SystemExit, match="No SVG files"):
        svg_datas([("assets", "assets")])
