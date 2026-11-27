from pathlib import Path
from typing import Final

import typer
from faran_visualizer import RerunRenderer, read

REPLAYS: Final = Path("docs/content/visualizations/mpcc-simulation")

app = typer.Typer(add_completion=False)


@app.command(
    help=(
        f"Writes the Rerun data of every replay in {REPLAYS} to a `.rrd` file next to "
        "it, for the replay page to pass to the Rerun web viewer."
    )
)
def main() -> None:
    for replay in sorted(REPLAYS.glob("*.frn")):
        write_rerun_data(replay)


def write_rerun_data(replay: Path) -> None:
    rerun_data = replay.with_suffix(".rrd")
    _ = rerun_data.write_bytes(read(replay, renderer=RerunRenderer()).contents)
    print(f"Wrote {rerun_data}")


if __name__ == "__main__":
    app()
