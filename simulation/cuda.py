"""Minimal CUDA driver & NVRTC adapter for NVIDIA devices. Requires the NVIDIA driver and a matching CUDA toolkit."""

import os
import ctypes as c
import ctypes.util
import pathlib
import sys

P, I, U, S = c.c_void_p, c.c_int, c.c_uint, c.c_size_t


def library(name):
    if sys.platform != "win32":
        if name == "nvrtc":
            for root in (os.getenv("NVRTC_DIR"), os.path.join(os.getenv("CUDA_PATH", ""), "lib64")):
                if root and os.path.isabs(root):
                    for dll in sorted(pathlib.Path(root).glob("libnvrtc.so*")):
                        return c.CDLL(str(dll))
        return c.CDLL(ctypes.util.find_library(name) or "lib" + name + ".so")
    if name == "cuda":
        return c.WinDLL("nvcuda.dll")
    roots = [
        os.getenv("NVRTC_DIR", ""),
        os.path.join(os.getenv("CUDA_PATH", ""), "bin"),
        os.path.join(os.getenv("CUDA_PATH", ""), "bin", "x64"),
    ]
    for root in roots:
        if root and os.path.isabs(root) and os.path.isdir(root):
            for dll in pathlib.Path(root).glob("nvrtc64_*.dll"):
                if ".alt." not in dll.name:
                    global dll_dir
                    dll_dir = os.add_dll_directory(root)
                    os.environ["PATH"] = root + os.pathsep + os.environ["PATH"]
                    return c.WinDLL(str(dll))
    raise OSError(
        "Set NVRTC_DIR to the CUDA Toolkit directory containing the NVRTC shared library."
    )


def ok(code):
    if code:
        raise RuntimeError("CUDA/NVRTC error " + str(code))


class Device:
    def __init__(self):
        a = self.api = library("cuda")
        self.compiler = library("nvrtc")
        self.ctx = P()
        ok(a.cuInit(0))
        ok(a.cuDevicePrimaryCtxRetain(c.byref(self.ctx), 0))
        ok(a.cuCtxSetCurrent(self.ctx))
        major, minor = I(), I()
        ok(a.cuDeviceGetAttribute(c.byref(major), 75, 0))
        ok(a.cuDeviceGetAttribute(c.byref(minor), 76, 0))
        self.arch = "--gpu-architecture=compute_%d%d" % (major.value, minor.value)
        self.functions = {}
        self.bufs = {}

    def kernel(self, code):
        if code in self.functions:
            return self.functions[code]
        a, b = self.api, self.compiler
        prog = P()
        ok(b.nvrtcCreateProgram(c.byref(prog), code.encode(), b"study.cu", 0, None, None))
        opts = (c.c_char_p * 2)(self.arch.encode(), b"--std=c++17")
        err = b.nvrtcCompileProgram(prog, len(opts), opts)
        l = S()
        ok(b.nvrtcGetProgramLogSize(prog, c.byref(l)))
        if l.value > 1:
            log = c.create_string_buffer(l.value)
            b.nvrtcGetProgramLog(prog, log)
            print(log.value.decode())
        ok(err)
        ok(b.nvrtcGetPTXSize(prog, c.byref(l)))
        ptx = c.create_string_buffer(l.value)
        ok(b.nvrtcGetPTX(prog, ptx))
        ok(b.nvrtcDestroyProgram(c.byref(prog)))
        mod, f = P(), P()
        ok(a.cuModuleLoadData(c.byref(mod), ptx))
        ok(a.cuModuleGetFunction(c.byref(f), mod, b"study"))
        self.functions[code] = f
        return f

    def run(self, f, grid, block, inputs, output):
        a = self.api
        bufs = []
        for i, v in enumerate(inputs + [output]):
            assert v.flags.c_contiguous
            if i not in self.bufs or self.bufs[i][1] < v.nbytes:
                if i in self.bufs:
                    ok(a.cuMemFree_v2(self.bufs[i][0]))
                p = P()
                ok(a.cuMemAlloc_v2(c.byref(p), S(v.nbytes)))
                self.bufs[i] = p, v.nbytes
            buf = self.bufs[i][0]
            if i < len(inputs):
                ok(a.cuMemcpyHtoD_v2(buf, P(v.ctypes.data), S(v.nbytes)))
            bufs.append(buf)
        args = (P * len(bufs))(*[c.addressof(p) for p in bufs])
        ok(a.cuLaunchKernel(f, *grid, *block, 0, None, args, None))
        ok(a.cuMemcpyDtoH_v2(P(output.ctypes.data), bufs[-1], S(output.nbytes)))
