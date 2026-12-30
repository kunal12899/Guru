"""Fill data/raw/tokenizers/ from official PyPI packages that bundle tokenizer files.

Use this where Hugging Face is unreachable. It downloads three wheels with
`pip download --no-deps` into a temporary folder, copies the tokenizer files
out of them, checks their SHA-256 and never imports or runs package code.

    python scripts/fetch_tokenizers.py
"""
from __future__ import annotations

import hashlib
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data" / "raw" / "tokenizers"

# (pip requirement, path inside the wheel, saved as, sha256)
FILES = [
    ("llama-models==0.3.0", "llama_models/llama3/tokenizer.model", "llama3.tiktoken",
     "82e9d31979e92ab929cd544440f129d9ecd797b69e327f80f17e1c50d5551b55"),
    ("llama-models==0.3.0", "llama_models/llama4/tokenizer.model", "llama4.tiktoken",
     "d0bdbaf59b0762c8c807617e2d8ea51420eb1b1de266df2495be755c8e0ed6ed"),
    ("mistral-common==1.13.1", "mistral_common/data/tekken_240911.json", "tekken_240911.json",
     "1948e2d48b0e7377f1bb5f1210f1ae5f984934e75713fc07e2452729b8365316"),
    ("mistral-common==1.13.1", "mistral_common/data/mistral_instruct_tokenizer_240323.model.v3",
     "mistral_v3.model", "9addc8bdce5988448ae81b729336f43a81262160ae8da760674badab9d4c7d33"),
    ("dashscope==1.20.14", "dashscope/resources/qwen.tiktoken", "qwen.tiktoken",
     "b2b1b8dfb5cc5f024bafc373121c6aba3f66f9a5a0269e243470a1de16a33186"),
]


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    reqs = sorted({r for r, *_ in FILES})
    with tempfile.TemporaryDirectory() as tmp:
        subprocess.run([sys.executable, "-m", "pip", "download", "--no-deps", "-q",
                        "-d", tmp, *reqs], check=True)
        wheels = list(Path(tmp).glob("*.whl"))
        ok = True
        for req, inner, name, sha in FILES:
            stem = req.split("==")[0].replace("-", "_")
            whl = next(w for w in wheels if w.name.lower().startswith(stem))
            data = zipfile.ZipFile(whl).read(inner)
            got = hashlib.sha256(data).hexdigest()
            status = "ok" if got == sha else f"SHA MISMATCH ({got})"
            ok &= got == sha
            (OUT / name).write_bytes(data)
            print(f"{name:<22} {status}")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
