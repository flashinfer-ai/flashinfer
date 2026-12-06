"""Options shared by standalone native workers and the test matrix plugin."""


def register_full_option(parser):
    """Register the shared option once, regardless of plugin loading order."""
    if getattr(parser, "_flashinfer_full_registered", False):
        return
    parser.getgroup("flashinfer").addoption(
        "--full",
        dest="full",
        action="store_true",
        default=False,
        help="run full parameter matrices instead of regular subsets",
    )
    parser._flashinfer_full_registered = True
