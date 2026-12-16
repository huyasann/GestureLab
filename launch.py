"""Launch a repository entry without requiring global PYTHONPATH or editable installation."""
from pathlib import Path
import os,sys,runpy,re
ROOT=Path(__file__).resolve().parent
DIRS=('src','experiments','tests','tools')
def main():
    if len(sys.argv)<2 or not re.fullmatch(r'[A-Za-z0-9_]+',sys.argv[1]):
        raise SystemExit('usage: python launch.py <entry> [arguments]')
    target=sys.argv[1]
    paths=[ROOT/d/(target+'.py') for d in DIRS]
    path=next((p for p in paths if p.is_file()),None)
    if path is None:raise SystemExit('Unknown entry: '+target)
    os.chdir(ROOT)
    sys.path[:0]=[str(ROOT/d) for d in DIRS]
    sys.argv=[str(path),*sys.argv[2:]]
    runpy.run_path(str(path),run_name='__main__')
if __name__=='__main__':main()
