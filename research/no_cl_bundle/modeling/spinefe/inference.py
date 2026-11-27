"""Isolate CUDA/nnUNet from the SolidWorks COM and VTK process on Windows."""
import argparse
from .imaging import segment

def main():
    p=argparse.ArgumentParser();p.add_argument('--ct',required=True);p.add_argument('--out',required=True);p.add_argument('--levels',nargs='+',required=True);p.add_argument('--device',default='gpu')
    a=p.parse_args();segment(a.ct,a.out,a.levels,a.device)

if __name__=='__main__':main()
