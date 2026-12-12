# Piano Notes Studio

A desktop app that turns piano recordings into sheet music, with the project's training dashboard built in. It replaced the Tkinter app (`python app.py`) and the separate dashboard server (`python web_app.py`), both removed.

- **Sheet:** engraved by [Verovio](https://www.verovio.org) from the app's MusicXML. A playback cursor and highlighted notes follow the music. Click a note to jump there.
- **Piano roll:** drawn on canvas, with the waveform, notes, pedal and chord lanes.
- **Notes and Chords tables:** virtualized, sortable, and they follow playback.
- **Playback:** Web Audio with instant seeking. Switch between the detected notes and the original recording.
- **Analysis:** your models or ByteDance, with progress and Cancel. Analysis settings are in a drawer.
- **Sheet settings panel:** tempo, meter, bar lines, key, grid, hand split, Beat This!, PM2S, beat refit.
- **Export:** MusicXML, MIDI, PDF, result JSON, notes audio (WAV), and Open in MuseScore.
- Light and dark themes. Your settings and recent files are remembered.
- **Training dashboard** in the left rail: **Training** (history charts, CSV/JSON/PNG export), **Benchmarks** (full-recording reports), **Models** (architecture explorer, CPU-only inspection) and **Colab** (notebook cells per version). Read-only; it refreshes every five seconds while open.

## Start it

Double-click **`Piano Notes Studio.exe`** in this folder, or use the Desktop / Start menu shortcut.

To open a file directly, run `Piano Notes Studio.exe "C:\path\recording.wav"`. A result `.json` works too.

The exe starts `pythonw studio\start.py` with the Python it was built against, so it uses the project's own torch, checkpoints and `piano_ml` code.

Errors from the windowless app go to `%LOCALAPPDATA%\PianoNotesStudio\app.log`. Preferences are in `prefs.json` in the same folder.

## Build (after changing the UI, or on a new machine)

```powershell
powershell -ExecutionPolicy Bypass -File studio\launcher\build.ps1 -Shortcuts
```

The script does the following:
- Installs `pywebview` if it is missing.
- Builds the web UI (`npm install` if needed, then `npm run build`).
- Draws the icon.
- Compiles the launcher with the C# compiler that ships with Windows.
- With `-Shortcuts`, adds Desktop and Start menu shortcuts.

It needs Node.js only for the build.

## Development

| What | Command |
|---|---|
| Backend only, then open the printed URL in a browser | `python studio\start.py --no-window --port 8765 --token dev` → `http://127.0.0.1:8765/#t=dev` |
| Live-reloading UI | the line above, plus `npm run dev` in `studio\web`, then open `http://localhost:5173/#t=dev` |
| Window with dev tools | `python studio\start.py --debug` |
| Python tests | `python -m unittest tests.test_studio_app tests.test_studio_dashboard` |
| Dashboard module tests | `node --test tests/test_training_chart.mjs tests/test_benchmark_core.mjs tests/test_signal_flow_layout.mjs` |
| UI tests | `npm test` in `studio\web` |

In a plain browser there are no native file dialogs; the app asks for a path instead.

## Layout

```
studio/
  start.py                 entry point (used by the exe)
  piano_studio/            Python backend: local server, session, jobs, prefs, dialogs
    server.py              127.0.0.1-only HTTP: JSON API, Server-Sent Events, media, static UI
    session.py             recording/results/sheet state; wraps piano_ml (no GUI code)
    jobs.py                background jobs (transcribe, ByteDance, render audio, beat refinement)
    dashboard.py           read-only training dashboard data (training logs, benchmarks, architectures, Colab)
  web/                     React + TypeScript + Vite front-end
    src/sheet/             Verovio worker, sheet engine (cursor, highlight, auto-scroll)
    src/roll/              canvas piano roll
    src/audio/player.ts    Web Audio player; one animation-frame clock drives every cursor
    src/dashboard/         Training, Benchmarks, Models and Colab pages (moved from piano_ml/web_static)
  launcher/                Launcher.cs, build.ps1, make_icon.py
```

### Security

The server listens only on 127.0.0.1. Every API, event and media request needs a token that is new at each launch, and a local Host header. Media requests can reach only the open recording and the rendered audio.
