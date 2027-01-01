# Inputs and measurements

RGB clips are normalized float32 arrays shaped (frames, height, width, 3).
Pass the frame rate in Hz. The optional `gpu` extra enables CUDA temporal
measurements on supported NVIDIA hardware. CPU is sufficient for the CLI.

## Flash analysis

`flash` reads sequentially with OpenCV, using the reported constant frame
rate and an area-averaged image with a longest side of up to 128 pixels.
The JSON reports general and red transition statistics, frame windows and
the result of the configured tests. Inspect timing and decode integrity
separately. Variable-rate footage, missing frames and unknown display
luminance limit interpretation. The result is a screening aid and cannot
certify a clip as safe.

For arrays use `flash_risk(frames, fps=fps)`. For incremental processing
use `series_risk(*flash_series(chunks, fps=fps), fps=fps)` with consecutive
chunks at a consistent resolution. Preserve every frame and keep the same
tracker across chunk boundaries. Evaluate any edited output again.

## Descriptors and novelty

`score` loads the requested frames, returning a descriptor and a weighted
aggregate. The aggregate does not include the flash screening decision.
For reproducible analysis record the analyzer version, weights, sampling
options and random seed.

Feature matrices have one row per dimension and one column per observation.
`segment` takes the observation rate in Hz and returns labelled intervals
in seconds. `feature_novelty` computes the checkerboard response directly
from normalized features. Use `novelty` for an existing square similarity
matrix. Matching weights on the two axes let the feature implementation
compute a squared norm without constructing the frame similarity matrix.

## Migration

Version 0.4 uses float32 measurement arrays, including temporal changes and
prediction outputs. Keep historical profiles labelled with their original
analyzer version. Replay source data before comparing measurements across
versions. Syncsummoner retains hardware policy, take acceptance and planning.

## Rhythm

`pyvidaesthetics.audio.analyze_audio(samples, sr, rng=rng)` takes a mono
float32 array, sample rate in Hz and a NumPy random generator. Beat and
downbeat times use seconds. Tempo uses BPM. The onset envelope and tempo
curve share the frame grid in `times`, with one surprisal value per beat in
`onset_ic`. Pass optional `bands` shaped (channels, samples) to retain
sample-aligned envelopes. The default result has zero envelope channels.

`band_spectrogram` uses left-aligned Hann windows and pools magnitudes into
geometric bands before log compression. Short inputs receive one padded
window. Positive spectral flux supplies onsets unless a librosa-compatible
`backend` is supplied. The beat tracker uses an autocorrelation tempo prior
and dynamic programming. Meter defaults to four. Beats in silence or very
short recordings are fallback estimates. Use `phrases` with sections,
downbeats and a bar count to subdivide labelled spans.

## Response exploration

Supply rows of responses with matching feature columns in the same units.
`pyvidaesthetics.exploration.farthest_first` selects predicted rows by
distance from calibration and previous selections. `score` uses independent
repeats to assess diversity, novelty, coverage, repeat error and identification.
`repeat_priority` ranks isolated rows or disagreements between two observations.
`repeat_errors` compares revisiting selected rows against uniform selection
and revisiting all rows, using a held-out fourth observation.
