#!/usr/bin/env python3
"""Generate the remote-GDB form of the immutable O13 property capture.

The native-x86 script owns all descriptor and breakpoint logic.  The QEMU
variant mechanically changes the recorded script identity, the CPU-dispatched
specialization boundaries, the OMP provenance, and the final launch command:
it attaches to `qemu-x86_64 -g 1234` instead of asking GDB to start a local
inferior.  Keeping the transformation explicit prevents the portability
capture from drifting from the native boundary definition.
"""

from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "var/gxtb_recovery/o13_properties/capture_final_properties.gdb"
OUTPUT = ROOT / "var/gxtb_recovery/o13_properties/capture_final_properties_qemu.gdb"


def main() -> None:
    text = SOURCE.read_text(encoding="utf-8")
    old_identity = (
        'script_path = "/work/var/gxtb_recovery/o13_properties/'
        'capture_final_properties.gdb"'
    )
    new_identity = (
        'script_path = "/work/var/gxtb_recovery/o13_properties/'
        'capture_final_properties_qemu.gdb"'
    )
    if text.count(old_identity) != 1:
        raise RuntimeError("native O13 script identity contract changed")
    text = text.replace(old_identity, new_identity)

    # The released dispatcher selects AVX-512 `.V` on the native x86 host and
    # AVX2 `.A` under qemu-x86_64.  These are the corresponding instruction
    # boundaries in the named released binary; descriptor ownership is
    # unchanged across the two specializations.
    replacements = {
        '"omp_num_threads": 1': (
            '"omp_num_threads": int(os.environ.get('
            '"O13_OMP_NUM_THREADS", "1"))'
        ),
        '"selected_runtime_variant": ".V"': (
            '"selected_runtime_variant": ".A"'
        ),
        "Selected next_scf.V output-state boundary": (
            "Selected next_scf.A output-state boundary"
        ),
        "*0x12235ee": "*0x12247b9",
        '"pc": "0x12235ee"': '"pc": "0x12247b9"',
        'read_register("r15")': 'read_register("r12")',
        "The .V post-processing specialization": (
            "The .A post-processing specialization"
        ),
        "*0x13e3915": "*0x13f34e1",
        "*0x13e3912": "*0x13f34de",
        '"pc_entry": "0x13e3912"': '"pc_entry": "0x13f34de"',
        '"pc_return": "0x13e3915"': '"pc_return": "0x13f34e1"',
    }
    for old, new in replacements.items():
        expected = 1
        if text.count(old) != expected:
            raise RuntimeError(
                f"native O13 specialization contract changed for {old!r}: "
                f"expected {expected}, found {text.count(old)}"
            )
        text = text.replace(old, new)

    native_tail = "\nrun\nquit\n"
    remote_tail = (
        "\npython\n"
        'gdb.execute("target remote localhost:1234")\n'
        'gdb.execute("continue")\n'
        "end\n"
        "quit\n"
    )
    if not text.endswith(native_tail):
        raise RuntimeError("native O13 launch tail contract changed")
    text = text[: -len(native_tail)] + remote_tail
    OUTPUT.write_text(text, encoding="utf-8")
    print(f"wrote {OUTPUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
