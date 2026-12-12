from importlib.metadata import PackageNotFoundError, version

try:
    __version__ = version("tiny-agentic-rl")
except PackageNotFoundError:
    __version__ = "0+local"
