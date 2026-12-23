"""Folders used by the scripts of this folder.

BASE     holds analysis/ and results/
ROOT     holds the BreathScope code and data: breathscope/, scripts/, models/, data/, results/
         (in the repository it is the folder above BASE; in the Supplementary Code it is BASE itself)
WEIGHTS  the five networks of SimResp
"""

import os

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ROOT = BASE if os.path.isdir(os.path.join(BASE, "breathscope")) else os.path.dirname(BASE)
WEIGHTS = next(
    (p for p in (os.path.join(BASE, "weights"), os.path.join(BASE, "simresp", "weights")) if os.path.isdir(p)), ""
)
