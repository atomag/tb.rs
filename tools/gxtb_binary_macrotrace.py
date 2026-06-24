#!/usr/bin/env python3
import os, sys, ctypes, ctypes.util, signal, struct, json, argparse, time, math

libc = ctypes.CDLL(ctypes.util.find_library("c"), use_errno=True)
libc.ptrace.restype = ctypes.c_long

PTRACE_TRACEME=0
PTRACE_PEEKTEXT=1
PTRACE_PEEKDATA=2
PTRACE_POKETEXT=4
PTRACE_CONT=7
PTRACE_SINGLESTEP=9
PTRACE_GETREGS=12
PTRACE_SETREGS=13
PTRACE_SETOPTIONS=0x4200
PTRACE_O_EXITKILL=0x00100000

class user_regs_struct(ctypes.Structure):
    _fields_=[
        ("r15",ctypes.c_ulonglong),("r14",ctypes.c_ulonglong),("r13",ctypes.c_ulonglong),("r12",ctypes.c_ulonglong),
        ("rbp",ctypes.c_ulonglong),("rbx",ctypes.c_ulonglong),("r11",ctypes.c_ulonglong),("r10",ctypes.c_ulonglong),
        ("r9",ctypes.c_ulonglong),("r8",ctypes.c_ulonglong),("rax",ctypes.c_ulonglong),("rcx",ctypes.c_ulonglong),
        ("rdx",ctypes.c_ulonglong),("rsi",ctypes.c_ulonglong),("rdi",ctypes.c_ulonglong),("orig_rax",ctypes.c_ulonglong),
        ("rip",ctypes.c_ulonglong),("cs",ctypes.c_ulonglong),("eflags",ctypes.c_ulonglong),("rsp",ctypes.c_ulonglong),
        ("ss",ctypes.c_ulonglong),("fs_base",ctypes.c_ulonglong),("gs_base",ctypes.c_ulonglong),("ds",ctypes.c_ulonglong),
        ("es",ctypes.c_ulonglong),("fs",ctypes.c_ulonglong),("gs",ctypes.c_ulonglong),
    ]

def ccheck(ret, name):
    if ret == -1:
        e = ctypes.get_errno()
        raise OSError(e, f"{name}: {os.strerror(e)}")
    return ret

def ptrace(req, pid, addr=0, data=0, name="ptrace"):
    return ccheck(libc.ptrace(req, pid, ctypes.c_void_p(addr), ctypes.c_void_p(data)), name)

def peek_word(pid, addr):
    ctypes.set_errno(0)
    v=libc.ptrace(PTRACE_PEEKDATA, pid, ctypes.c_void_p(addr), None)
    e=ctypes.get_errno()
    if v == -1 and e:
        raise OSError(e, f"peek @0x{addr:x}: {os.strerror(e)}")
    return v & 0xffffffffffffffff

def poke_word(pid, addr, word):
    ptrace(PTRACE_POKETEXT, pid, addr, word & 0xffffffffffffffff, "poke")

def read_mem(pid, addr, n):
    if addr == 0 or n <= 0:
        return b""
    out=bytearray()
    aligned = addr & ~7
    prefix = addr - aligned
    total = prefix + n
    for off in range(0, total, 8):
        try:
            word=peek_word(pid, aligned+off)
        except OSError:
            break
        out.extend(struct.pack("<Q", word))
    return bytes(out[prefix:prefix+n])

def read_u64(pid, addr):
    b=read_mem(pid, addr, 8)
    if len(b) < 8:
        return None
    return struct.unpack("<Q", b)[0]

def read_f64(pid, addr):
    b=read_mem(pid, addr, 8)
    if len(b) < 8:
        return None
    return struct.unpack("<d", b)[0]

def get_regs(pid):
    regs=user_regs_struct()
    ptrace(PTRACE_GETREGS, pid, 0, ctypes.addressof(regs), "getregs")
    return regs

def set_regs(pid, regs):
    ptrace(PTRACE_SETREGS, pid, 0, ctypes.addressof(regs), "setregs")

def set_break(pid, addr, saved):
    if addr in saved:
        return
    word=peek_word(pid, addr)
    saved[addr]=word
    poke_word(pid, addr, (word & ~0xff) | 0xcc)

def clear_break(pid, addr, saved):
    word=saved.pop(addr, None)
    if word is not None:
        poke_word(pid, addr, word)

def summarize(vals):
    finite=[v for v in vals if isinstance(v,(int,float)) and math.isfinite(v)]
    if not finite:
        return {"count":len(vals), "finite":0}
    return {
        "count":len(vals), "finite":len(finite),
        "min":min(finite), "max":max(finite),
        "mean":sum(finite)/len(finite),
        "l2":math.sqrt(sum(v*v for v in finite)),
        "first":finite[:min(8,len(finite))],
    }

def looks_descriptor(words):
    # Intel Fortran descriptor normally: base ptr, elem len, flags/reserved, flags, rank, type, dim...
    if len(words) < 12:
        return False
    elem=words[1]
    rank=words[4]
    if elem not in (1,2,4,8,16):
        return False
    if not (1 <= rank <= 6):
        return False
    for i in range(rank):
        idx=6+3*i
        if idx >= len(words):
            return False
        extent=words[idx]
        stride=words[idx+1] if idx+1 < len(words) else 0
        if extent == 0 or extent > 100000:
            return False
        if abs(ctypes.c_longlong(stride).value) > 10**9:
            return False
    return True

def decode_descriptor(pid, addr, max_elements=50000, full=True):
    raw=read_mem(pid, addr, 0x30+0x18*6)
    words=[]
    for i in range(0, len(raw)//8*8, 8):
        words.append(struct.unpack("<Q", raw[i:i+8])[0])
    rec={"addr":f"0x{addr:x}", "raw_words":[f"0x{w:016x}" for w in words[:24]]}
    if not looks_descriptor(words):
        rec["is_descriptor"]=False
        return rec
    base=words[0]
    elem_len=words[1]
    rank=words[4]
    dims=[]
    for i in range(rank):
        extent=int(words[6+3*i])
        stride=ctypes.c_longlong(words[7+3*i]).value
        lower=ctypes.c_longlong(words[8+3*i]).value
        dims.append({"extent":extent, "stride":stride, "lower":lower})
    shape=[d["extent"] for d in dims]
    rec.update({"is_descriptor":True,"base":f"0x{base:x}","elem_len":elem_len,"rank":rank,"shape":shape,"dims":dims})
    n=1
    for s in shape:
        n*=s
    rec["num_elements"]=n
    if base == 0 or elem_len != 8 or n <= 0 or n > max_elements:
        rec["dumped"]=False
        return rec
    # Read f64 in Fortran descriptor memory order: dim0 fastest, last dim slowest.
    vals=[]
    def visit(dim, off):
        if dim < 0:
            v=read_f64(pid, base+off)
            vals.append(v if v is not None else float("nan"))
            return
        for i in range(shape[dim]):
            visit(dim-1, off+i*dims[dim]["stride"])
    visit(rank-1,0)
    rec["summary"]=summarize(vals)
    if full:
        rec["values_colmajor"]=vals
    else:
        rec["values_head"]=vals[:64]
    rec["dumped"]=True
    return rec

def dump_args(pid, regs, max_elements, full):
    args={
        "rdi":regs.rdi, "rsi":regs.rsi, "rdx":regs.rdx,
        "rcx":regs.rcx, "r8":regs.r8, "r9":regs.r9,
    }
    out={}
    for name, ptr in args.items():
        rec={"ptr":f"0x{ptr:x}"}
        if ptr:
            try:
                rec["descriptor"]=decode_descriptor(pid, ptr, max_elements=max_elements, full=full)
            except Exception as e:
                rec["descriptor_error"]=str(e)
                try:
                    rec["mem64"]=[f"0x{x:016x}" for x in struct.unpack("<"+"Q"*16, read_mem(pid, ptr, 128))]
                except Exception as e2:
                    rec["mem64_error"]=str(e2)
        out[name]=rec
    return out

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--addr", required=True, help="breakpoint symbol address, e.g. 0x1212da0")
    ap.add_argument("--label", default="bp")
    ap.add_argument("--out", required=True)
    ap.add_argument("--stdout", default=None)
    ap.add_argument("--stderr", default=None)
    ap.add_argument("--max-hits", type=int, default=200)
    ap.add_argument("--max-elements", type=int, default=100000)
    ap.add_argument("--head-only", action="store_true")
    ap.add_argument("--", dest="sep", action="store_true")
    ap.add_argument("cmd", nargs=argparse.REMAINDER)
    args=ap.parse_args()
    if args.cmd and args.cmd[0] == "--":
        args.cmd=args.cmd[1:]
    if not args.cmd:
        raise SystemExit("missing command")
    bp=int(args.addr,0)
    stdout_fd=None; stderr_fd=None
    if args.stdout:
        stdout_fd=os.open(args.stdout, os.O_CREAT|os.O_WRONLY|os.O_TRUNC, 0o644)
    if args.stderr:
        stderr_fd=os.open(args.stderr, os.O_CREAT|os.O_WRONLY|os.O_TRUNC, 0o644)
    pid=os.fork()
    if pid==0:
        try:
            libc.ptrace(PTRACE_TRACEME, 0, None, None)
            if stdout_fd is not None:
                os.dup2(stdout_fd, 1)
            if stderr_fd is not None:
                os.dup2(stderr_fd, 2)
            os.execvpe(args.cmd[0], args.cmd, os.environ.copy())
        except Exception as e:
            print(f"child exec error: {e}", file=sys.stderr)
            os._exit(127)
    if stdout_fd is not None: os.close(stdout_fd)
    if stderr_fd is not None: os.close(stderr_fd)
    _, status=os.waitpid(pid,0)
    if not os.WIFSTOPPED(status):
        raise RuntimeError(f"child did not stop initially: {status}")
    ptrace(PTRACE_SETOPTIONS, pid, 0, PTRACE_O_EXITKILL, "setoptions")
    saved={}
    set_break(pid, bp, saved)
    active=None
    ret_breaks={}  # addr -> original word
    events=[]
    hit=0
    exit_status=None
    ptrace(PTRACE_CONT, pid, 0, 0, "cont")
    while True:
        try:
            wpid,status=os.waitpid(pid,0)
        except ChildProcessError:
            break
        if os.WIFEXITED(status):
            exit_status=os.WEXITSTATUS(status)
            break
        if os.WIFSIGNALED(status):
            exit_status=128+os.WTERMSIG(status)
            break
        if not os.WIFSTOPPED(status):
            continue
        sig=os.WSTOPSIG(status)
        regs=get_regs(pid)
        rip=regs.rip
        # Breakpoint stops with RIP = addr + 1.
        baddr=rip-1
        if sig == signal.SIGTRAP and baddr == bp:
            hit += 1
            clear_break(pid, bp, saved)
            regs.rip=bp
            set_regs(pid, regs)
            ret_addr=read_u64(pid, regs.rsp)
            ev={"phase":"entry","label":args.label,"hit":hit,
                "rip":f"0x{bp:x}", "rsp":f"0x{regs.rsp:x}", "ret":f"0x{ret_addr:x}" if ret_addr else None,
                "registers":{k:f"0x{getattr(regs,k):x}" for k in ["rdi","rsi","rdx","rcx","r8","r9"]},
                "args":dump_args(pid, regs, args.max_elements, not args.head_only)}
            events.append(ev)
            active={"hit":hit, "ret":ret_addr, "entry_args_ptrs":ev["registers"], "entry_regs": {k:getattr(regs,k) for k in ["rdi","rsi","rdx","rcx","r8","r9"]}}
            if ret_addr:
                set_break(pid, ret_addr, ret_breaks)
            if hit >= args.max_hits:
                # Still allow current function to return, then detach-ish by continuing without rearming.
                pass
            ptrace(PTRACE_CONT, pid, 0, 0, "cont")
            continue
        if sig == signal.SIGTRAP and baddr in ret_breaks:
            # We are at return address before executing instruction at ret destination.
            clear_break(pid, baddr, ret_breaks)
            regs.rip=baddr
            set_regs(pid, regs)
            ev={"phase":"return","label":args.label,"hit":active["hit"] if active else None,
                "rip":f"0x{baddr:x}", "rax":f"0x{regs.rax:x}",
                "args":{}}
            if active:
                # Dump same argument descriptors after function body completed.
                class R: pass
                r=R()
                for nm,val in active["entry_regs"].items():
                    setattr(r,nm,val)
                ev["args"]=dump_args(pid, r, args.max_elements, not args.head_only)
            events.append(ev)
            active=None
            if hit < args.max_hits:
                set_break(pid, bp, saved)
            ptrace(PTRACE_CONT, pid, 0, 0, "cont")
            continue
        # Other stop. Pass signal through except SIGTRAP.
        ptrace(PTRACE_CONT, pid, 0, 0 if sig==signal.SIGTRAP else sig, "contsig")
    out={"label":args.label,"addr":f"0x{bp:x}","cmd":args.cmd,"exit_status":exit_status,"events":events}
    with open(args.out,"w") as f:
        json.dump(out,f)
    if exit_status not in (0,None):
        sys.exit(exit_status)

if __name__ == "__main__":
    main()
