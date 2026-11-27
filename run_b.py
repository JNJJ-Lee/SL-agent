"""Run from this checkout with its own sources and model assets."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent/'src'))
from experiments.hybrid_line_b.portable import main
if __name__=='__main__':main()
