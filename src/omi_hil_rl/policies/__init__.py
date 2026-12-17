"""Policy plugins available in the unified OMI insertion project."""

from dataclasses import dataclass
import json
from pathlib import Path


@dataclass(frozen=True)
class PolicyPlugin:
    """Installed policy metadata and its lazy Python entrypoint."""

    name: str
    directory: Path

    def metadata(self):
        return json.loads((self.directory / "plugin.json").read_text())


def available_plugins():
    """List plugin metadata without importing model or ROS dependencies."""
    root = Path(__file__).parent
    return [PolicyPlugin(path.name, path) for path in sorted(root.iterdir())
            if path.is_dir() and (path / "plugin.json").is_file()]
