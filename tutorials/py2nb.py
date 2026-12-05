"""Convert the tutorial sources (tutorials/src/*.py, cells separated by '# %%', markdown cells '# %% [markdown]') to notebooks.
usage: python tutorials/py2nb.py [names...]   (writes tutorials/<name>.ipynb without outputs; execute with run_tutorials.py)"""
import os, sys
import nbformat

HERE = os.path.dirname(os.path.abspath(__file__))


def convert(src, dst):
    cells, kind, buf = [], None, []

    def flush():
        if kind is None:
            return
        text = '\n'.join(buf).strip('\n')
        if kind == 'markdown':
            text = '\n'.join(l[2:] if l.startswith('# ') else ('' if l.strip() == '#' else l) for l in text.split('\n'))
            cells.append(nbformat.v4.new_markdown_cell(text))
        elif text:
            cells.append(nbformat.v4.new_code_cell(text))

    for line in open(src).read().split('\n'):
        if line.startswith('# %%'):
            flush()
            kind, buf = ('markdown' if '[markdown]' in line else 'code'), []
        else:
            buf.append(line)
    flush()
    nb = nbformat.v4.new_notebook(cells=cells, metadata={'kernelspec': {'name': 'python3', 'display_name': 'Python 3', 'language': 'python'},
                                                         'language_info': {'name': 'python'}})
    nbformat.write(nb, dst)


names = sys.argv[1:] or sorted(f[:-3] for f in os.listdir(os.path.join(HERE, 'src')) if f.endswith('.py'))
for n in names:
    convert(os.path.join(HERE, 'src', n + '.py'), os.path.join(HERE, n + '.ipynb'))
    print('wrote', n + '.ipynb')
