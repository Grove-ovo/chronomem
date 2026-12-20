<!-- Describe the change and why it is needed. Link the issue it closes, if there is one. -->

## What an agent will notice

<!-- A user of the engine: new behaviour, changed behaviour, nothing. If a published
     benchmark figure changes, say which one and why. -->

## Checklist

- [ ] Tests cover the change; a defect fix has a regression test that failed before.
- [ ] `pytest`, `ruff check .` and `mypy` pass locally.
- [ ] No `MemoryStore` or `sqlite3` connection is left open by the tests.
- [ ] `CHANGELOG.md` has an entry under *Unreleased*, if a user can notice the change.
- [ ] The public interface is unchanged, or the change is explained here.
