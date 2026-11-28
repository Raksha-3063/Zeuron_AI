# Tests

Run the suite from the repository root with:

```powershell
.\.venv\Scripts\python.exe -m pytest -q
```

Coverage includes joint-angle geometry and coordinate selection, invalid and
partial landmarks, timestamp-aware filtering/kinematics, squat phases, jump
takeoff/ground-return landing, tracking loss, bounded pipeline history,
MediaPipe result conversion, and one-to-one ground-truth event matching.
