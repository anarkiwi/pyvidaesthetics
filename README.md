# pyvidaesthetics

Perceptual video and audio analysis for Python 3.12+ on Linux. Includes
flash screening, clip descriptors, spatial and temporal metrics, motion,
colour difference, audio-visual alignment, surprisal and novelty segmentation.
Use `pyvidaesthetics.audio` for beat and phrase analysis and
`pyvidaesthetics.exploration` for diverse sampling and repeatability scoring.
Generate seeded video with `stimulus.Stimulus`, evaluate changes with
`matched` and `response`, and compare forecasts with `horizons`.

```sh
pip install pyvidaesthetics
pip install "pyvidaesthetics[forecast]"  # optional tree forecasts
pyvidaesthetics score clip.mp4 --max-frames 120 --max-width 320
pyvidaesthetics flash clip.mp4
```

```python
from pyvidaesthetics import feature_novelty, flash_risk, segment

risk = flash_risk(rgb_frames, fps=30)
curve = feature_novelty(features, kernel_frames=80)
sections = segment(features, rate=10)
```

See [inputs and measurements](docs/metrics.md) for shapes, timing and limitations.
Extracted from [Syncsummoner](https://github.com/anarkiwi/syncsummoner).
