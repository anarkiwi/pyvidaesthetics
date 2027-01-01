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
