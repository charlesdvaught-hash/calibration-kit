# -*- coding: utf-8 -*-
"""Smoke test: load a small GGUF and check tokenizer-derived metadata."""
import os
import sys

from llama_cpp import Llama

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
import _solve_pipeline as sp


def main():
    model_path = os.path.join(
        os.environ["USERPROFILE"], "Downloads", "Qwen3.5-2B.Q5_K_M.gguf"
    )
    if not os.path.exists(model_path):
        print(f"Model not found: {model_path}")
        return 1

    print("Loading model...", flush=True)
    llm = Llama(
        model_path=model_path,
        n_ctx=4096,
        verbose=False,
        n_threads=4,
    )
    print(f"Vocab size: {llm.n_vocab()}", flush=True)

    print("Building structural blacklist...", flush=True)
    bl = sp.build_structural_blacklist(llm)
    print(f"Structural tokens: {len(bl)}", flush=True)

    # Sample a few structural token texts.
    sample = []
    for tid in sorted(bl)[:10]:
        b = llm._model.token_to_piece(int(tid))
        if isinstance(b, bytes):
            b = b.split(b"\x00")[0].decode("utf-8", errors="replace")
        sample.append((tid, repr(b)))
    print("Sample structural tokens:", sample)

    # Tokenize the Qwen thinking close tag.
    for tag in ["\u003cthink\u003e", "\u003c\u002fthink\u003e"]:
        ids = llm.tokenize(tag.encode("utf-8"), add_bos=False)
        pieces = []
        for tid in ids:
            b = llm._model.token_to_piece(int(tid))
            if isinstance(b, bytes):
                b = b.split(b"\x00")[0].decode("utf-8", errors="replace")
            pieces.append((tid, repr(b)))
        print(f"{tag!r} tokenizes into {len(ids)} token(s): {pieces}")

    # Test the _piece helper logic we'll use in _calibrate_pipeline.py.
    def _piece(tid):
        s = llm._model.token_to_piece(int(tid))
        if isinstance(s, bytes):
            s = s.split(b"\x00")[0].decode("utf-8", errors="ignore")
        return s.rstrip("\x00")

    print("Structural token sample via _piece:", [_piece(tid) for tid in sorted(bl)[:5]])
    return 0


if __name__ == "__main__":
    sys.exit(main())
