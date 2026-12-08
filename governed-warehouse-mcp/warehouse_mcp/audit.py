import json
import time
from pathlib import Path


class AuditLog:
    """One JSON line per tool call: what the agent asked, what ran, what came back."""

    def __init__(self, path):
        self.path = Path(path) if path else None
        if self.path:
            self.path.parent.mkdir(parents=True, exist_ok=True)

    def write(self, **event):
        if not self.path:
            return
        event = {"ts": time.strftime("%Y-%m-%dT%H:%M:%S"), **event}
        with self.path.open("a") as f:
            f.write(json.dumps(event, default=str) + "\n")
