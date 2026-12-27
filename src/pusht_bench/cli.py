"""Command-line interface for pusht-imitation-bench."""

import typer

app = typer.Typer(
    name="pusht-bench",
    help="Closed-loop PushT imitation learning benchmark CLI.",
    no_args_is_help=True,
)


@app.callback()
def main() -> None:
    """Closed-loop PushT imitation learning benchmark CLI."""


@app.command()
def version() -> None:
    """Print the installed package version."""
    from pusht_bench import __version__

    typer.echo(__version__)


if __name__ == "__main__":
    app()
