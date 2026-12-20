"""The find_similar pipeline, one stage per module.

`pipeline.find_similar` is the entry point. `find_similar.py` at the
package root stays as the seam: the old names are importable from there,
and `seam.py` is how the stages reach the ones tests replace.
"""
