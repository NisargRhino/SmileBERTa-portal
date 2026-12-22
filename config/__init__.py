"""Configuration that more than one part of the platform has to agree on.

Nothing here imports Flask, RDKit or torch, so these modules stay importable
from a test, a script or the generator without pulling in the whole app.
"""
