import importlib.metadata

try:
    __version__ = importlib.metadata.version("cs336_basics_my")
except importlib.metadata.PackageNotFoundError:
    pass
