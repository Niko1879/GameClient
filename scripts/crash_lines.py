"""Function names and lines for a headless crash: crash_lines.py ENGINE.exe < the engine's 'ReplayFailure stack' line."""
import ctypes as c
from ctypes import wintypes as w
import sys
D = c.WinDLL('dbghelp'); P = c.c_void_p(4242)
class Symbol(c.Structure):
    _fields_ = [('size', w.ULONG), ('type', w.ULONG), ('r', c.c_uint64*2), ('index', w.ULONG), ('length', w.ULONG),
                ('base', c.c_uint64), ('flags', w.ULONG), ('value', c.c_uint64), ('address', c.c_uint64), ('register', w.ULONG),
                ('scope', w.ULONG), ('tag', w.ULONG), ('name_len', w.ULONG), ('max_len', w.ULONG), ('name', c.c_char*512)]
class Line(c.Structure):
    _fields_ = [('size', w.DWORD), ('key', c.c_void_p), ('number', w.DWORD), ('file', c.c_char_p), ('address', c.c_uint64)]
D.SymSetOptions(0x10 | 0x2)
D.SymInitialize.argtypes = [c.c_void_p, c.c_char_p, w.BOOL]; D.SymInitialize(P, None, False)
D.SymLoadModuleEx.argtypes = [c.c_void_p, c.c_void_p, c.c_char_p, c.c_char_p, c.c_uint64, w.DWORD, c.c_void_p, w.DWORD]
D.SymLoadModuleEx.restype = c.c_uint64
base = D.SymLoadModuleEx(P, None, sys.argv[1].encode(), None, 0x10000000, 0, None, 0)
D.SymFromAddr.argtypes = [c.c_void_p, c.c_uint64, c.c_void_p, c.c_void_p]
D.SymGetLineFromAddr64.argtypes = [c.c_void_p, c.c_uint64, c.c_void_p, c.c_void_p]
for word in sys.stdin.read().split():
    try: offset = int(word, 16)
    except ValueError: continue
    s = Symbol(size=88, max_len=511); off = c.c_uint64(); l = Line(size=c.sizeof(Line)); d = w.DWORD()
    if D.SymFromAddr(P, base+offset, c.byref(off), c.byref(s)) and s.tag == 5:
        line = D.SymGetLineFromAddr64(P, base+offset-1, c.byref(d), c.byref(l))
        print(word, s.name.decode(), f"{l.file.decode().split(chr(92))[-1]}:{l.number}" if line else '')
