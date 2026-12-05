"""Execute the tutorial notebooks in place (outputs stored in the .ipynb files).
usage: python tutorials/run_tutorials.py [--kernel NAME] [names...]
Run from an environment with eclare-sc[tutorials] installed; the kernel defaults to this interpreter (registered as
'eclare-tutorials' in its prefix if needed). ECLARE_TUTORIAL_DATA must point to the tutorial dataset."""
import argparse, os, subprocess, sys, time
import nbformat
from nbclient import NotebookClient
from jupyter_client.kernelspec import KernelSpecManager

HERE = os.path.dirname(os.path.abspath(__file__))
ap = argparse.ArgumentParser()
ap.add_argument('names', nargs='*')
ap.add_argument('--kernel', default='eclare-tutorials')
ap.add_argument('--timeout', type=int, default=7200)
a = ap.parse_args()
if a.kernel == 'eclare-tutorials' and a.kernel not in KernelSpecManager().find_kernel_specs():
    subprocess.run([sys.executable, '-m', 'ipykernel', 'install', '--sys-prefix', '--name', a.kernel,
                    '--display-name', 'Python (eclare tutorials)'], check=True)
names = a.names or sorted(f[:-6] for f in os.listdir(HERE) if f.endswith('.ipynb'))
for n in names:
    path = os.path.join(HERE, n + '.ipynb')
    nb = nbformat.read(path, as_version=4)
    t0 = time.time()
    NotebookClient(nb, timeout=a.timeout, kernel_name=a.kernel, resources={'metadata': {'path': HERE}}).execute()
    nb.metadata['kernelspec'] = {'name': 'python3', 'display_name': 'Python 3', 'language': 'python'}  # portable metadata
    nbformat.write(nb, path)
    print(f'{n}: executed in {time.time() - t0:.0f} s', flush=True)
