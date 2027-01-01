# AGENTS.md

This file provides guidance for agentic coding assistants working in this repository.

## Build, Lint, and Test Commands

### Running the Application
```bash
uv run python main.py
```

### Installing Dependencies
```bash
uv sync
```
> Keep `uv.lock` in sync (`uv lock`) whenever modifying `pyproject.toml` — CI runs `uv sync --frozen --extra build`.

### Building Executable
```bash
uv sync --frozen --extra build
uv run --frozen pyinstaller Decoding-Explorer-Windows.spec
```

### Running Tests
```bash
# Run all tests
uv run pytest

# Run specific test file
uv run pytest tests/unit/test_modular_decoders.py

# Run single test
uv run pytest tests/unit/test_modular_decoders.py::test_heuristic_post_filter_live_tuning_and_reset

# Run by marker
uv run pytest -m unit
uv run pytest -m integration
uv run pytest -m e2e

# Run with verbose output
uv run pytest -v

# Generate coverage report
uv run pytest --cov=. --cov-report=html
```

### Python Version
- Python `3.10.16–3.10.18` required (see `pyproject.toml` and `.python-version`)

---

## Code Style Guidelines

### Imports
- Use absolute imports: `from package.module import Class`
- Group imports in this order: stdlib, third-party, local application
- Sort imports alphabetically within each group
- Use type hint imports from `typing` module

```python
import os
import sys
from pathlib import Path
from typing import Optional, list, dict

import numpy as np
from PyQt6.QtWidgets import QMainWindow

from model.file_item import FileItem
```

### Dataclasses
- Use `@dataclass` for model classes with default values
- Use `field(default_factory=...)` for mutable defaults (lists, dicts)
- Place dataclasses in `/model/` directory

```python
from dataclasses import dataclass, field
from typing import Optional

@dataclass
class MetaData:
    max_size: int = 10000
    reference_channel: int = 0
    flors_layers: list[int] | None = None
```

### Type Hints
- Use Python 3.10+ union syntax: `int | str` instead of `Union[int, str]`
- Use `Optional[X]` for nullable types (not `X | None` for consistency)
- Use `numpy.typing.NDArray` for numpy arrays
- Use concrete types for collections: `list[str]`, `dict[str, int]`

### Naming Conventions
- **Classes**: PascalCase (`FileItem`, `MetadataView`)
- **Functions/methods**: snake_case (`load_image`, `apply_shading`)
- **Variables**: snake_case (`max_size`, `bright_field`)
- **Constants**: SCREAMING_SNAKE_CASE (`MAX_ZOOM`, `DEFAULT_CHANNEL`)
- **Private members**: leading underscore (`_internal_method`, `_cache`)

### File Organization
- **Model** (`/model/`): Data structures, dataclasses, enums
- **View** (`/view/`): PyQt6 UI components, dialogs, widgets
- **ViewModel** (`/viewmodel/`): Business logic, state management, signals, background tasks, ETA estimation
- **Decoders** (`/decoders/`): Pluggable bead decoding registry (`registry.py`), contracts & `PostFilter` adapters (`base.py`), built-ins (`builtins.py`), and `lr_v9` classifier wrapper (`heuristic_classifier.py`) — see `docs/DECODERS.md`
- **Assets** (`/assets/`): Packaged UI icons, StarDist models, and decoder weight files (`assets/decoders/heuristic_lr_v9.json`)
- **Root**: Core runtime modules (`utils.py`, `image_processing.py`, `align_arrays.py`, `heuristic_v8.py`, `heuristic_numba.py`)

### MVVM Architecture
- Views emit signals; ViewModels connect to them
- ViewModels own Models and expose data via signals
- Views never import ViewModels directly (use signals/slots)
- Use `pyqtSignal` for inter-component communication

### Error Handling
- Use custom error messages that help users understand what went wrong
- Emit signals for errors in background threads (`self.align_error.emit(msg)`)
- Show QMessageBox for user-facing errors
- Use `try/except` with specific exception types, not bare `except:`

```python
try:
    result = risky_operation()
except ValueError as e:
    self.align_error.emit(f"Invalid value: {e}")
    return None
```

### Threading
- Long-running operations must use QThread
- Emit progress signals: `self.progress.emit(percentage, message)`
- Check `_is_running` flag for cancellation support
- Never directly modify UI from background threads

### PyQt6 Patterns
- Use `pyqtSignal` and `pyqtSlot` for type-safe signals
- Connect signals with `.connect()` and disconnect when cleaning up
- Use `QTimer.singleShot(0, callback)` for deferred execution
- Override event handlers with proper signature (`mousePressEvent(self, event)`)

### No Comments (Per Project Convention)
- Do not add comments unless explicitly requested
- Code should be self-documenting
- Complex logic should be extracted into well-named functions

### Array Slicing
- Always apply `max_size` constraint when loading images for dialogs:
```python
max_size = int(file_item.metadata.max_size)
return image[:max_size, :max_size]
```

### Image Processing
- Use memory mapping for large images: `tifffile.memmap(path, shape, mode="r")`
- Process channels as first dimension: `image[channel_index, y, x]`
- Use `to_uint8()` from `utils` for display conversion
