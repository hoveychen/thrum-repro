"""Refresh the reference images and color comparison textures."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'pipeline'))
from studies import refresh
if __name__=='__main__':
    for person in sys.argv[1:]:refresh(person)
