"""Execute notebook cells in a local IPython session and persist rich outputs.

Avoids a separate Jupyter kernel process; uses the interpreter running this script.
"""
from pathlib import Path
import os
import sys
import json
import csv
import nbformat
from IPython.core.interactiveshell import InteractiveShell
from IPython.utils.capture import capture_output

root = Path(__file__).resolve().parents[1]
os.chdir(root)
path = root / (sys.argv[1] if len(sys.argv) > 1 else '01_clustering.ipynb')
if path.resolve().parent != root or path.suffix != '.ipynb':
    raise ValueError('Choose a notebook in the project root.')
nb = nbformat.read(path, as_version=4)
shell = InteractiveShell.instance()
shell.enable_gui = lambda gui=None: None  # Inline plots need no GUI event loop.
shell.run_line_magic('matplotlib', 'inline')
count = 0
for cell in nb.cells:
    if cell.cell_type != 'code':
        continue
    count += 1
    print(f'Executing code cell {count}', flush=True)
    with capture_output(stdout=True, stderr=True, display=True) as captured:
        result = shell.run_cell(cell.source, store_history=True)
    outputs = []
    if captured.stdout:
        outputs.append(nbformat.v4.new_output('stream', name='stdout', text=captured.stdout))
    if captured.stderr:
        outputs.append(nbformat.v4.new_output('stream', name='stderr', text=captured.stderr))
    for rich in captured.outputs:
        outputs.append(nbformat.v4.new_output('display_data', data=rich.data, metadata=rich.metadata or {}))
    cell.outputs = outputs
    cell.execution_count = count
    if result.error_before_exec or result.error_in_exec:
        nbformat.write(nb, path.with_name(path.stem + '.failed.ipynb'))
        raise RuntimeError(f'Cell {count} failed') from (result.error_before_exec or result.error_in_exec)
result_cells = [c for c in nb.cells if c.cell_type == 'markdown' and c.metadata.get('classification_result')]
if result_cells:
    notes = json.loads((root / 'outputs/classification/explanation_notes.json').read_text(encoding='utf-8'))
    with (root / 'outputs/classification/test_results.csv').open(newline='', encoding='utf-8') as f:
        results = list(csv.DictReader(f))
    manifest = json.loads((root / 'outputs/classification/analysis_manifest.json').read_text(encoding='utf-8'))
    preferred = manifest['preferred_from_training_cv']
    selected = next(r for r in results if r['method'] == preferred and r['rule'] == 'validation F1')
    default = next(r for r in results if r['method'] == preferred and r['rule'] == 'default')
    baseline = next(r for r in results if r['method'] == 'Always no purchase')
    comparison = ' '.join(
        f"At its validation-selected threshold, {r['method']} has test precision {float(r['precision']):.3f}, "
        f"recall {float(r['recall']):.3f} and F1 {float(r['f1']):.3f}."
        for r in results if r['rule'] == 'validation F1')
    notes['test'] += '\n\n' + comparison
    notes['test'] += (f"\n\nFor {preferred}, test F1 is {float(default['f1']):.3f} at the default threshold "
                      f"and {float(selected['f1']):.3f} at the validation-selected threshold. ")
    if float(selected['f1']) < float(default['f1']):
        notes['test'] += ('The cut-off that improved validation F1 did not improve test F1. '
                          'This illustrates uncertainty in threshold selection; I do not switch cut-offs after inspecting the test set. ')
    notes['test'] += (f"The preferred model has Brier score {float(selected['brier']):.3f}, compared with "
                      f"{float(baseline['brier']):.3f} for the always-no-purchase reference. ")
    if float(selected['brier']) > float(baseline['brier']):
        notes['test'] += ('Its better ranking does not mean better probability estimates under this measure. '
                          'The class-weighted forest curve is below the calibration diagonal, showing overestimated '
                          'purchase rates in the displayed score bins. I would examine calibration on separate development '
                          'data before treating its scores as reliable probabilities.')
    notes['conclusion'] += (' Ranking and probability reliability give different answers here: random forest ranks sessions '
                            'better, while logistic regression has the lower Brier score and follows the calibration diagonal '
                            'more closely in this test. The preferred family reflects my declared AP objective, rather than '
                            'being the best model for every possible decision.')
    for cell in result_cells:
        cell.source = '**What I found:** ' + notes[cell.metadata['classification_result']]
text_result_cells = [c for c in nb.cells if c.cell_type == 'markdown' and c.metadata.get('text_result')]
if text_result_cells:
    notes = json.loads((root / 'outputs/text_mining/explanation_notes.json').read_text(encoding='utf-8'))
    for cell in text_result_cells:
        cell.source = '**What I found:** ' + notes[cell.metadata['text_result']]
nbformat.validate(nb)
nbformat.write(nb, path)
print(f'Success: executed {count} code cells and saved {path}', flush=True)
