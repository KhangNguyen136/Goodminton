"""Command-line entry point: run one stage or the whole pipeline on a video.

    uv run python -m cli --help
"""

from __future__ import annotations

import typer

import court_model as cm

app = typer.Typer(help="Badminton video stats pipeline.", no_args_is_help=True)


@app.command()
def court() -> None:
    """Print the court model's named keypoints in meters."""
    typer.echo(f"Court {cm.COURT_WIDTH} x {cm.COURT_LENGTH} m, net at y = {cm.NET_Y}")
    typer.echo(f"{'keypoint':<40} {'x':>6} {'y':>6}")
    for kp in sorted(cm.KEYPOINTS.values(), key=lambda k: (k.y, k.x)):
        typer.echo(f"{kp.name:<40} {kp.x:>6.2f} {kp.y:>6.2f}")


@app.command()
def version() -> None:
    """Print the pipeline version."""
    typer.echo("shuttle-cv 0.1.0")


if __name__ == "__main__":
    app()
