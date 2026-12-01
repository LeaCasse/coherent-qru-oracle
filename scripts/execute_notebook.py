"""Execute the worked examples and save the resulting notebook."""
from pathlib import Path
import os
import nbformat
from IPython.core.interactiveshell import InteractiveShell
from IPython.utils.capture import capture_output
ROOT=Path(__file__).resolve().parents[1]
os.chdir(ROOT)
n=nbformat.read(ROOT/'notebooks/reproduce_paper.ipynb',as_version=4)
shell=InteractiveShell.instance()
count=0
for cell in n.cells:
 if cell.cell_type!='code':continue
 count+=1;cell.outputs=[];cell.execution_count=count
 with capture_output() as captured:
  result=shell.run_cell(cell.source,store_history=True)
  result.raise_error()
 if captured.stdout:cell.outputs.append(nbformat.v4.new_output('stream',name='stdout',text=captured.stdout))
 if captured.stderr:cell.outputs.append(nbformat.v4.new_output('stream',name='stderr',text=captured.stderr))
 for output in captured.outputs:
  cell.outputs.append(nbformat.v4.new_output('display_data',data=output.data,metadata=output.metadata))
 print(f'Executed cell {count}',flush=True)
nbformat.validate(n)
(ROOT/'outputs').mkdir(exist_ok=True)
nbformat.write(n,ROOT/'outputs/reproduce_paper.ipynb')
print('Notebook executed without errors')
