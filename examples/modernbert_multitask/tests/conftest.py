"""Test-wide setup: force fully offline behaviour before anything imports.

Setting these in ``conftest`` guarantees they are in place before the test
modules (and thus ``transformers`` / ``datasets``) are imported, so an
accidental network reach fails fast instead of hanging the suite.
"""

from __future__ import annotations

import os

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
