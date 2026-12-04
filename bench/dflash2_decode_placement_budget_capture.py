"""Score the preselected byte-limited placement on independent stock routes."""

from pathlib import Path
import sys

sys.dont_write_bytecode = True
import dflash2_blend_independent_capture as capture
import dflash2_decode_placement_budget_replay as budget


KEY = 'dflash2_decode_placement_budget_capture_v1'
THIS = str(Path(__file__).resolve().relative_to(capture.bank.P))
PLAN = dict(capture.PLAN,
    scope='One stock DFlash2 process for each independent 96K thinking body. Score only the byte-limited '
          'map already selected by the committed training replay. The stock map supplies the actual routes.',
    evidence='Reconstruct the exact previously recorded replay and verify its selected rank before launch. '
             'Require the stock replay to reconcile with native job and entry counts. Advance only with '
             'fewer CPU jobs and fewer logical packed bytes on both bodies. Do not reselect using these '
             'bodies. This diagnostic establishes neither live speed nor actual RAM or PCIe traffic.')


def placement():
    expected = capture.basis.validation.committed(capture.bank.RESULT, (budget.KEY,))
    actual, selected = budget.study()
    revision = expected['source_commit']
    capture.require(all(budget.replay.sha(budget.replay.git('show', revision + ':' + path)) == sha
                        for path, sha in actual['source_sha256'].items())
                    and dict(actual, source_commit=revision) == expected
                    and selected is not None and expected['advance_to_independent_capture'],
                    'require the reproducible committed byte-limited selection and its prose-suffix gate')
    return selected


def experiment():
    ctx = capture.experiment(key=KEY, plan=PLAN, read_placement=placement,
                             extra_pins=(THIS, *budget.INPUTS))
    ctx.THIS = THIS
    return ctx


if __name__ == '__main__':
    capture.primary.clock.main(experiment())
