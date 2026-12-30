# Configuration file for the Sphinx documentation of PyShockFlow.
# Build locally from the docs folder with:  make html  (or  make.bat html  on Windows)

project = "PyShockFlow"
author = "Matthias Van Mechelen"
copyright = "2026, Matthias Van Mechelen, Francesco Neri and Matteo Pini"
release = "0.1.0"

extensions = [
    "sphinx.ext.mathjax",
]

exclude_patterns = []

html_theme = "sphinx_rtd_theme"
html_static_path = ["_static"]
html_css_files = ["custom.css"]
html_theme_options = {
    "navigation_depth": 2,
    "collapse_navigation": True,
}

numfig = True
