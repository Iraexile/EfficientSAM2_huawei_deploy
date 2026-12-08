"""Isolated toolchain setup; existing torch environment remains unchanged."""
import os,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[3]
sys.path.insert(0,str(ROOT/'.runtime'))
os.environ['TRITON_CACHE_DIR']=str(ROOT/'.runtime/cache')
os.environ['CC']=str(ROOT/'.runtime/triton/runtime/tcc/tcc.exe')
os.environ['CUDA_PATH']=str(ROOT/'.runtime/triton/backends/nvidia')
