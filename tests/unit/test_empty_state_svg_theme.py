from PyQt6.QtCore import QRectF
from PyQt6.QtGui import QColor, QImage, QPainter


def _set_background(widget, color: QColor) -> None:
    palette = widget.palette()
    palette.setColor(widget.backgroundRole(), color)
    widget.setPalette(palette)


def _opaque_pixels(image: QImage) -> list[QColor]:
    colors = []
    for y in range(image.height()):
        for x in range(image.width()):
            color = image.pixelColor(x, y)
            if color.alpha() > 200:
                colors.append(color)
    return colors


def _render_icon(widget) -> QImage:
    image = QImage(96, 96, QImage.Format.Format_ARGB32_Premultiplied)
    image.fill(QColor(0, 0, 0, 0))
    painter = QPainter(image)
    try:
        widget._paint_themed_svg(painter, QRectF(0, 0, 96, 96))
    finally:
        painter.end()
    return image


def test_svg_color_is_light_on_dark_background(mock_file_table_widget):
    _set_background(mock_file_table_widget, QColor("#2b2b2b"))

    color = mock_file_table_widget._empty_state_svg_color()

    assert color == QColor("#aaaaaa")


def test_svg_color_is_dark_on_light_background(mock_file_table_widget):
    _set_background(mock_file_table_widget, QColor("#ffffff"))

    color = mock_file_table_widget._empty_state_svg_color()

    assert color == QColor("#555555")


def test_painted_svg_uses_theme_color_instead_of_black(mock_file_table_widget):
    widget = mock_file_table_widget
    _set_background(widget, QColor("#ffffff"))

    pixels = _opaque_pixels(_render_icon(widget))

    assert pixels
    assert all(
        pixel.red() == 0x55 and pixel.green() == 0x55 and pixel.blue() == 0x55
        for pixel in pixels
    )
    assert not any(pixel == QColor("#000000") for pixel in pixels)


def test_missing_svg_file_uses_embedded_icon(tmp_path, monkeypatch):
    monkeypatch.setattr(
        "view.file_table_widget.resource_path",
        lambda relative: str(tmp_path / "missing.svg"),
    )
    from view.file_table_widget import load_upload_svg

    renderer = load_upload_svg()

    assert renderer.isValid()
    assert renderer.defaultSize().width() == 800


def test_lfs_pointer_uses_embedded_icon(tmp_path, monkeypatch):
    pointer = tmp_path / "upload.svg"
    pointer.write_bytes(b"version https://git-lfs.github.com/spec/v1\n")
    monkeypatch.setattr(
        "view.file_table_widget.resource_path", lambda relative: str(pointer)
    )
    from view.file_table_widget import load_upload_svg

    renderer = load_upload_svg()

    assert renderer.isValid()
    assert renderer.defaultSize().width() == 800


def test_valid_svg_file_is_used(tmp_path, monkeypatch):
    svg = tmp_path / "upload.svg"
    svg.write_bytes(
        b"<svg xmlns='http://www.w3.org/2000/svg' width='12' height='12' "
        b"viewBox='0 0 12 12'></svg>"
    )
    monkeypatch.setattr(
        "view.file_table_widget.resource_path", lambda relative: str(svg)
    )
    from view.file_table_widget import load_upload_svg

    renderer = load_upload_svg()

    assert renderer.isValid()
    assert renderer.defaultSize().width() == 12
