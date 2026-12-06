import os

_SKIP_DIRS = {
    ".git",
    ".pytest_cache",
    ".venv",
    "__pycache__",
    "build",
    "dist",
    "venv",
}


def svg_datas(
    datas: list[tuple[str, str]], search_root: str = "."
) -> list[tuple[str, str]]:
    bundled_dirs = [
        os.path.normpath(os.path.join(search_root, src))
        for src, _dest in datas
        if os.path.isdir(os.path.join(search_root, src))
    ]
    found = False
    for dirpath, dirnames, filenames in os.walk(search_root):
        dirnames[:] = [name for name in dirnames if name not in _SKIP_DIRS]
        for filename in filenames:
            if not filename.lower().endswith(".svg"):
                continue
            src = os.path.normpath(os.path.join(dirpath, filename))
            _require_svg_document(src)
            found = True
            if _already_bundled(src, bundled_dirs):
                continue
            dest = os.path.dirname(os.path.relpath(src, search_root)).replace("\\", "/")
            datas.append((os.path.relpath(src, search_root), dest or "."))
    if not found:
        raise SystemExit("No SVG files found to bundle")
    return datas


def _require_svg_document(path: str) -> None:
    with open(path, "rb") as handle:
        payload = handle.read()
    if payload.startswith(b"version https://git-lfs.github.com/spec/v1"):
        raise SystemExit(f"{path} is a Git LFS pointer, not an SVG")
    if b"<svg" not in payload.lower():
        raise SystemExit(f"{path} is not an SVG document")


def _already_bundled(path: str, bundled_dirs: list[str]) -> bool:
    for root in bundled_dirs:
        if path == root or path.startswith(root + os.sep):
            return True
    return False
