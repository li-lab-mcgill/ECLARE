"""Execute the tutorial notebooks in place (outputs stored in the .ipynb files).
usage: python tutorials/run_tutorials.py [--kernel NAME] [names...]
Run from an environment with eclare-sc[tutorials] installed; the kernel defaults to this interpreter (registered as
'eclare-tutorials' in its prefix if needed). ECLARE_TUTORIAL_DATA must point to the tutorial dataset."""
import argparse, os, subprocess, sys, time
import nbformat
from nbclient import NotebookClient

HERE = os.path.dirname(os.path.abspath(__file__))
ap = argparse.ArgumentParser()
ap.add_argument('names', nargs='*')
ap.add_argument('--kernel', default='eclare-tutorials')
ap.add_argument('--timeout', type=int, default=7200)
a = ap.parse_args()
if a.kernel == 'eclare-tutorials':  # kernel = this interpreter, via a kernel spec in a temporary JUPYTER_PATH entry (takes precedence)
    import json, tempfile
    kdir = os.path.join(tempfile.mkdtemp(prefix='eclare_kernels_'), 'kernels', a.kernel)
    os.makedirs(kdir)
    json.dump({'argv': [sys.executable, '-m', 'ipykernel_launcher', '-f', '{connection_file}'],
               'display_name': 'Python (eclare tutorials)', 'language': 'python'}, open(os.path.join(kdir, 'kernel.json'), 'w'))
    os.environ['JUPYTER_PATH'] = os.path.dirname(os.path.dirname(kdir)) + os.pathsep + os.environ.get('JUPYTER_PATH', '')
names = a.names or sorted(f[:-6] for f in os.listdir(HERE) if f.endswith('.ipynb'))
for n in names:
    path = os.path.join(HERE, n + '.ipynb')
    nb = nbformat.read(path, as_version=4)
    t0 = time.time()
    NotebookClient(nb, timeout=a.timeout, kernel_name=a.kernel, resources={'metadata': {'path': HERE}}).execute()
    for c in nb.cells:  # warnings on stderr carry local paths: not kept in the committed notebooks
        if c.cell_type == 'code':
            c.outputs = [o for o in c.outputs if not (o.output_type == 'stream' and o.name == 'stderr')]
    nb.metadata['kernelspec'] = {'name': 'python3', 'display_name': 'Python 3', 'language': 'python'}  # portable metadata
    nbformat.write(nb, path)
    print(f'{n}: executed in {time.time() - t0:.0f} s', flush=True)
