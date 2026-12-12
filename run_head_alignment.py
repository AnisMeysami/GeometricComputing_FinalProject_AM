# -*- coding: utf-8 -*-
"""
Start the Head Alignment & Atlas Deformation GUI.
@author: Anis Meysami
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from app import HeadAlignApp

SUBJECT_FOLDER = None
ATLAS_FILE = None

if __name__ == "__main__":
    folder = sys.argv[1] if len(sys.argv) > 1 else SUBJECT_FOLDER
    atlas = sys.argv[2] if len(sys.argv) > 2 else ATLAS_FILE
    HeadAlignApp(subject_folder=folder, atlas_file=atlas).run()
