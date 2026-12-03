# Recording timestamps

One file per lecture, `<lecture>.json`: for lines of `<lecture>.py`, the time in the lecture
recording where the line is explained. Times only; no transcript text.

| Field | Meaning |
|---|---|
| `format` | File format version (currently 1). |
| `lecture`, `file` | Lecture name and the notes file it covers (e.g. `games.py`). |
| `recordings` | Recordings of this lecture, newest first. A line uses the newest recording that has it. |
| `recordings[].term`, `.date` | Term and date of the recording (e.g. `Autumn 2026`, `2026-10-27`). |
| `recordings[].panopto` | Where to watch it: Panopto `host` and `session` ID. |
| `recordings[].notes_commit` | Commit of this repo whose notes the lecture used. |
| `recordings[].aligner` | Method that computed the times (for reference). |
| `recordings[].lines[].code` | A line's exact text (leading and trailing whitespace removed). |
| `recordings[].lines[].copy` | Which copy, if the same text appears more than once (0-based; omitted for 0). |
| `recordings[].lines[].t` | Seconds into the recording where the line is explained. |

Lines are matched to the current notes by exact text, never by line number, so editing the notes
doesn't shift other lines' times; an edited line simply has no time until the next recording.
