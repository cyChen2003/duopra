"""Commit tensor checkpoints atomically on the destination filesystem."""

import hashlib
import json
import os
import tempfile
from pathlib import Path

import torch


def identity(settings):
    return hashlib.sha256(
        json.dumps(settings, sort_keys=True, default=str, allow_nan=False).encode()
    ).hexdigest()


def save(state, destination):
    destination = Path(destination)
    with tempfile.NamedTemporaryFile(
        dir=destination.parent, suffix=".partial", delete=False
    ) as stream:
        path = Path(stream.name)
        try:
            torch.save(state, stream)
            stream.flush()
            os.fsync(stream.fileno())
            os.replace(path, destination)
            fd = os.open(destination.parent, os.O_RDONLY)
            try:
                os.fsync(fd)
            finally:
                os.close(fd)
        finally:
            path.unlink(missing_ok=True)
