"""
Streamlit Cloud / Alternate Entrypoint Wrapper.
Delegates cleanly to app.py so both `streamlit run app.py` and
`streamlit run streamlit_app.py` behave identically.
"""

import os
import runpy
import sys

ROOT_DIR = os.path.dirname(os.path.abspath(__file__))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

runpy.run_path(os.path.join(ROOT_DIR, "app.py"), run_name="__main__")
