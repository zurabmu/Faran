# Contributing to Faran

Hi! Thanks for considering contributing to Faran. All contributions are welcome, from typo fixes to architectural changes. Here's a quick guide to get you started, but feel free to reach out if you have any questions or need help.

## Development Setup

### Prerequisites

- Python ≥ 3.13
- [uv](https://github.com/astral-sh/uv) (recommended) or pip
- [just](https://github.com/casey/just) (optional, for convenience)

### Getting Started

1. Clone the repository:
   ```bash
   git clone https://gitlab.com/risk-metrics/faran.git
   cd faran
   ```

2. Create a virtual environment and install dependencies:
   ```bash
   uv sync
   ```

   This installs all dependency groups by default. See the [uv documentation](https://docs.astral.sh/uv/getting-started/installation/) to install uv if you haven't already.

3. (Optional) Install pre-commit hooks:
   ```bash
   uv run pre-commit install
   ```

   These will run some checks for you before each commit, but you can also run them manually later.

## The Quick Guide

1. Create a branch from `main` with a [descriptive name](#branch-naming-convention).
2. Make your changes following the [design guide](DESIGN.md).
3. Add tests for any new functionality.
4. Run the full check suite:
    - `just check` (recommended), or
    - `uv run ruff check --fix && uv run ruff format && uv run pyright && uv run pytest` (manually).
5. Update documentation if needed.
6. Write [commit messages](#commit-messages) and a [merge request](#merge-requests) that follow the conventions below.
7. Open an issue if you have any questions or need help.

## Branch Naming Convention

Depending on the type of work, use the following format for branch names:
- **Feature**: `feature/<short-description>`
- **Bugfix**: `bugfix/<short-description>`
- **Refactor**: `refactor/<short-description>`
- **Performance**: `performance/<short-description>`
- **Documentation**: `docs/<short-description>`
- **Tests**: `tests/<short-description>`
- **Chore**: `chore/<short-description>`
- **Other**: `other/<short-description>`

## Commit Messages

A commit makes one change, and the subject names the change:

- Start with a capitalized verb in the imperative, such as Add, Implement, Fix, Remove, Rename, Move, Extract, Rework, Improve or Migrate.
- Name the component and the change, and leave the reason for the body.
- Keep the subject under 60 characters, and never over 72. End the subject without a period.
- When the subject needs "and" to join two changes, split the commit.

| Instead of | Write |
| --- | --- |
| Plot the commanded effort of each joint of the distributed demo against the effort limit of the joint | Plot joint efforts against the effort limits in the demo |
| Rename reference trajectories to paths, since they are parameterized by arc length and not by time | Rename reference trajectories to paths |
| Show the help of the distributed demo commands, and make the text of the demo name the planners | Add help to the demo commands<br>Name the planners and parts in the demo text |

Most commits need no body. Add a body of one to three sentences when the reason for the change is not clear from the subject and the diff. The body does not list files or repeat the diff.

## Merge Requests

Pick the template in GitLab that matches the change: Default (a new feature), Bug Fix, Refactor, Docs or Chore, or Demo or CLI. The title follows the rules for commit subjects, because GitLab adds the title to the message of the merge commit.

Write the description for a reviewer who has not seen the work:

- Fill in each section of the template with one or two sentences or a short list, and keep the whole description under about 200 words.
- Describe what changes for a user of Faran and why. The diff shows which files changed, so do not describe each file or the implementation.
- Show a change to the public API as a short code example instead of describing the API in prose.

## Running Things

### Linting & Formatting

```bash
uv run ruff check --fix
uv run ruff format
```

### Type Checking

```bash
uv run pyright
```

### Tests

```bash
# Run unit tests
uv run pytest

# Run with coverage
uv run pytest --cov=faran --cov-report=term-missing

# Run specific test
uv run pytest tests/test_mppi.py -k "test_that_mppi_favors"

# Run documentation examples
uv run pytest -m docs  # --visualize will generate visualizations

# Run benchmarks
uv run pytest -m benchmark --benchmark-json=benchmark.json
```

### Integration Tests

```bash
just integration-tests <test>                   # Run integration tests
just integration-tests list <test>              # List integration tests
just integration-tests visualize <test>         # Run integration tests and generate visualizations of each
```

You can filter tests by specifying the optional `<test>` argument, which can be any [expression you would pass to the pytest `-k` option](https://docs.pytest.org/en/stable/example/markers.html#keyword-expressions). For example, `"test_that_planner_avoids_pedestrians[configuration1-jax-unicycle-pedestrian]"`, `pedestrian`, or `three_laps or pedestrian`. Quote the expression when it contains brackets or spaces.

The generated visualizations are saved under `tests/visualizations/` as `.frn` files. You can open a visualization by running `just view <files>`.

If you don't have `just`, run the following commands:

```bash
uv run pytest -m integration -k <test>               # Run integration tests
uv run pytest -m integration -k <test> --visualize   # Run integration tests and generate visualizations
```

### Documentation

```bash
just docs-watch
```

Visit `http://127.0.0.1:8000/faran/` to preview. See [docs/README.md](docs/README.md) for the other preview commands and for more details on how to write the documentation.

## Further Reading

For our code style, testing philosophy, and design conventions, see the [Design Guide](DESIGN.md).
