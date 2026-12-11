"""Launch the LookAtMyQuant CUDA browser chat on native Windows."""

import argparse
import contextlib
import ctypes
import io
import mmap
import msvcrt
import os
import sys
from ctypes import wintypes


kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
kernel32.CreateFileMappingW.argtypes = (
    wintypes.HANDLE, wintypes.LPVOID, wintypes.DWORD, wintypes.DWORD, wintypes.DWORD, wintypes.LPCWSTR,
)
kernel32.CreateFileMappingW.restype = wintypes.HANDLE
kernel32.MapViewOfFile.argtypes = (
    wintypes.HANDLE, wintypes.DWORD, wintypes.DWORD, wintypes.DWORD, ctypes.c_size_t,
)
kernel32.MapViewOfFile.restype = wintypes.LPVOID
kernel32.UnmapViewOfFile.argtypes = (wintypes.LPVOID,)
kernel32.CloseHandle.argtypes = (wintypes.HANDLE,)

PAGE_READONLY = 0x02
FILE_MAP_READ = 0x04


def read_at(fd, size, offset):
    """Read a binary range without changing the shared file position."""
    if size < 0 or offset < 0:
        raise ValueError("size and offset must be nonnegative")
    size = min(size, os.fstat(fd).st_size - offset)
    if size <= 0:
        return b""
    start = offset - offset % mmap.ALLOCATIONGRANULARITY
    relative_offset = offset - start
    # CPython's mmap on Windows moves the CRT descriptor's file position.
    mapping = kernel32.CreateFileMappingW(msvcrt.get_osfhandle(fd), None, PAGE_READONLY, 0, 0, None)
    if not mapping:
        raise ctypes.WinError(ctypes.get_last_error())
    try:
        high, low = divmod(start, 1 << 32)
        view = kernel32.MapViewOfFile(mapping, FILE_MAP_READ, high, low, relative_offset + size)
        if not view:
            raise ctypes.WinError(ctypes.get_last_error())
        try:
            return ctypes.string_at(view + relative_offset, size)
        finally:
            kernel32.UnmapViewOfFile(view)
    finally:
        kernel32.CloseHandle(mapping)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=("mobile", "14.7gb"), required=True)
    parser.add_argument("--port", type=int, default=8080)
    parser.add_argument("--router-mode", choices=("stock", "fast"), default="stock")
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()

    import torch

    if not torch.cuda.is_available():
        sys.exit("CUDA is unavailable. Check the Windows NVIDIA driver.")
    if args.model == "14.7gb" and torch.cuda.get_device_properties(0).total_memory < 14_700_000_000:
        sys.exit("The 14.7 GB model exceeds this GPU's VRAM. Select the mobile split.")

    # The pinned runtime uses os.pread concurrently for cold experts and embeddings.
    if not hasattr(os, "pread"):
        os.pread = read_at

    from runtime_mlx.cli import main as lamq

    suffix = "3.5-10.6GB" if args.model == "mobile" else "14.7GB"
    model_id = f"Qwen4-35B-A3B-LookAtMyQuant-{suffix}"
    repo = f"shinmegamiboson/{model_id}"
    model_args = [repo, "--device", "cuda"]
    if args.model == "mobile":
        model_args += ["--router-mode", args.router_mode]

    if args.check:
        # Only capture the generated answer. The runtime sends progress to stderr.
        answer = io.StringIO()
        with contextlib.redirect_stdout(answer):
            status = lamq(["generate", *model_args, "--max-tokens", "24",
                           "--prompt", "日本の首都を一言で答えてください。"])
        print(answer.getvalue(), end="")
        if status:
            return status
        if "東京" not in answer.getvalue():
            sys.exit("The Japanese test question did not return Tokyo.")
        return 0

    return lamq(["serve", *model_args, "--host", "127.0.0.1", "--port", str(args.port),
                 "--ui", "--model-id", model_id, "--context", "2048",
                 "--max-tokens", "256", "--reasoning-effort", "none"])


if __name__ == "__main__":
    sys.exit(main())
