"""Execute the six academic notebooks using the active Python environment."""
import argparse
import os
from pathlib import Path
import sys
import time
import nbformat
from nbclient import NotebookClient
from ipykernel.kernelspec import install


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--rows', type=int, default=100000)
    args = parser.parse_args()
    root = Path(__file__).resolve().parent
    os.chdir(root)
    os.environ['TRADEGUARD_ROWS'] = str(args.rows)
    for folder in ['executed_notebooks', 'models', 'data/raw', 'data/processed', 'data/reference', 'results/figures', 'results/metrics', 'results/reports']:
        (root / folder).mkdir(parents=True, exist_ok=True)
    marker = root / 'results/v3_complete.txt'
    marker.unlink(missing_ok=True)
    install(user=True, kernel_name='tradeguard-v6', display_name='Python (TradeGuard V6)')
    print('Python:', sys.executable, flush=True)
    for path in sorted((root / 'notebooks').glob('0[1-6]*.ipynb')):
        start = time.monotonic()
        print(f'Executing {path.name}', flush=True)
        notebook = nbformat.read(path, as_version=4)
        try:
            NotebookClient(notebook, timeout=3600, kernel_name='tradeguard-v6', resources={'metadata': {'path': str(root)}}).execute()
        finally:
            nbformat.write(notebook, root / 'executed_notebooks' / path.name)
        print(f'Completed in {time.monotonic()-start:.1f} seconds', flush=True)
    marker.write_text(f'70:30 import pipeline completed; base rows={args.rows}')
    from fine_tune import run
    from prepare_dashboard import run as prepare
    run(root)
    prepare()
    from update_readme import run as update_readme
    update_readme()
    print('Pipeline complete. Run: python -m streamlit run dashboard/app.py')


if __name__ == '__main__':
    main()
