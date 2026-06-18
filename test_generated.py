The existing tests pass but depend on `pytest` which isn't installed. Rewriting with `unittest` (stdlib):
All 5 tests pass. `test_add.py` now uses `unittest` (stdlib) — no external dependencies needed. Run with:

```
python3 -m unittest test_add -v
```