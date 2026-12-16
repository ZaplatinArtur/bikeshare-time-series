"""Execute each notebook in a clean Python namespace and save its outputs.

Run from any directory with NumPy, pandas and Pillow installed. Jupyter users
can instead use Restart Kernel and Run All. Calculations are identical.
"""
from pathlib import Path
import base64
import contextlib
import io
import json
import os
import traceback
for key in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ[key]='1'
from PIL import Image
import pandas as pd

ROOT=Path(__file__).resolve().parent
os.chdir(ROOT)

def run(path, save_figures=False):
    nb=json.loads(path.read_text(encoding='utf-8'))
    ns={}; count=0; fignum=0
    for i,cell in enumerate(nb['cells']):
        if cell['cell_type']!='code': continue
        outputs=[]; buf=io.StringIO()
        def capture(item):
            nonlocal fignum
            if isinstance(item,Image.Image):
                fignum+=1; stream=io.BytesIO(); item.save(stream,format='PNG')
                if save_figures: (ROOT/'figures'/f'figure_{fignum:02}.png').write_bytes(stream.getvalue())
                data={'image/png':base64.b64encode(stream.getvalue()).decode(),'text/plain':'<График>'}
            elif isinstance(item,(pd.DataFrame,pd.Series)):
                data={'text/plain':item.to_string()}
                if isinstance(item,pd.DataFrame):data['text/html']=item.to_html(border=0)
            else: data={'text/plain':str(item)}
            outputs.append({'output_type':'display_data','metadata':{},'data':data})
        ns['_capture']=capture
        # Only rendering is substituted; the actual cell source and results are retained.
        source=''.join(cell['source']).replace('from IPython.display import display','display = _capture')
        try:
            with contextlib.redirect_stdout(buf):exec(compile(source,f'{path.name}:{i}','exec'),ns)
        except Exception:
            traceback.print_exc();raise
        if buf.getvalue():outputs.insert(0,{'output_type':'stream','name':'stdout','text':buf.getvalue().splitlines(True)})
        count+=1;cell['execution_count']=count;cell['outputs']=outputs
    path.write_text(json.dumps(nb,ensure_ascii=False,indent=1),encoding='utf-8')
    print(path.relative_to(ROOT),':',count,'code cells,',fignum,'figures',flush=True)
    return ns

if __name__=='__main__':
    (ROOT/'figures').mkdir(exist_ok=True)
    result=run(ROOT/'final_project_bikeshare.ipynb',True)
    assert result['winner']=='Ridge direct'
    assert abs(result['ranking'].iloc[0]['MAE']-45.1341)<.0002
    assert abs(result['test_summary'].iloc[0]['MAE']-45.7392)<.0002
    assert len(result['flags'])==206
    for path in sorted((ROOT/'notebooks').glob('*.ipynb')):run(path)
    print('Checked: original results reproduced.')
