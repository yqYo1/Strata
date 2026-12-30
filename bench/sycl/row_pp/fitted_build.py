"""Compose the verified QSA implementation with a fitted PP window."""

import fcntl
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import shift_build as shift
import mid_render
import wide_render
from shift_build import LOCK, ROOT, check, pp_link, unit, verified_generator

FILES = shift.FILES + tuple(
    str(p.resolve().relative_to(ROOT))
    for p in (Path(__file__), Path(mid_render.__file__), mid_render.MID, Path(wide_render.__file__))
)


def sources():
    pair = wide_render.render(prompt_view=shift.caller)
    generator = verified_generator.contiguous_state(pair[wide_render.GEN])
    prompt = pair[wide_render.PREFILL]
    header = f'#include "{mid_render.MID}"'
    check(
        generator.count(header) == prompt.count(header) == 1
        and generator.count("::row_engine::prefill_mid::Capture midpoint(") == 1
        and prompt.count("save->at_split(") == 1
        and prompt.count("row_bytes_pass.attend(") == 1
        and "Prefix::pitch && cap == 2051" in prompt
        and "MIDPOINT 41" in prompt and "ROWWIDE " in generator,
        "serial PP and midpoint ownership",
    )
    return generator, prompt


def validate():
    unit.validate(FILES)
    pp_link.inputs()


def identity(work, revision, products):
    validate()
    check(work != pp_link.CAPACITY, "separate PP worker")
    unit.identity(work, revision, products, FILES)
    generator, prompt = sources()
    for path, text in ((pp_link.QSA, shift.render()), (shift.PREFILL, prompt), (wide_render.GEN, generator)):
        check((work / path.name).read_text() == text, path.name)


if __name__ == "__main__":
    with LOCK.open("r") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        validate()
        # Exercise all source anchors before creating the build directory.
        sources()
        pp_link.relink(shift.render, "strata-row-fitted-", prefill_view=lambda: sources()[1],
                       entry_render=lambda: sources()[0])
        validate()
