import os
import tempfile

# Antes de importar src.api: que su cliente de Chroma no toque data/chroma.
os.environ.setdefault("CHROMA_PATH", tempfile.mkdtemp(prefix="chroma-tests-"))
