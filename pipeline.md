# Detection Pipeline

This skill ships a single CLI entrypoint:

- `run_ui_acceptance.py`

## Acquisition Gate

Before the CLI runs, the skill must resolve an authoritative local `design.png`.

Fast path:

1. If the user already provided a local design image, use it directly.
2. If the user provided a Figma URL or node ID, call the desktop Figma MCP service first.
   - `get_design_context`
   - `get_screenshot`
3. Materialize the Figma screenshot to a local file.
4. Only then call `run_ui_acceptance.py`.

Stop conditions:

- If desktop Figma MCP does not yield a local design image promptly, stop and request an exported PNG.
- Do not attempt browser login, cache scraping, desktop cache reverse engineering, or synthetic design reconstruction as part of the default path.
- The comparator is only valid when both inputs are authoritative local files.

## Runtime Contract

Inputs to the CLI:

- `--design`: exported Figma image or any reference screenshot
- `--actual`: implementation screenshot
- `--output`: folder for HTML + JSON + debug PNGs

Outputs:

- `report.html`: self-contained interactive report
- `report.json`: machine-readable issue list and metadata
- `aligned-actual.png`: screenshot after alignment
- `diff-mask.png`: merged pixel/structure mask
- `overlay.png`: transparent comparison overlay with `design 60% / actual 40%`

## Detection Stages

1. Border crop
   - Removes transparent or near-uniform margins so alignment is not biased by empty canvas.
2. System UI masking
   - Detects portrait mobile captures and excludes iOS/Android status bars plus bottom home/gesture areas from acceptance.
   - Prevents OS chrome from polluting visual QA results.
3. Feature alignment
   - First tries ORB + constrained similarity transform.
   - Then refines with translation-only ECC for pixel-tight overlap.
   - Perspective warping is intentionally avoided because it can introduce tilt and shear in otherwise flat screenshots.
4. Deep diff synthesis
   - CIE Lab color-distance mask for style drift.
   - SSIM-derived structure mask for layout/content drift.
   - The ignored system-UI bands are zeroed out before diffing.
   - Connected components convert raw difference maps into reportable regions.
5. Heuristic issue extraction
   - Component boxes compare width/height/position/color/radius.
   - Text lines compare line-box size, line-gap, approximate glyph spacing, and ink density.
   - OCR, when available, adds string-level content checks.
   - Final issue boxes are tightened against the diff mask so highlights stay close to the real defect region.
6. Report generation
   - A self-contained HTML file embeds images as base64 and binds issue cards to highlighted regions.
   - The overlay view must use transparent blending, not a heatmap.
   - The issue list must use a fixed annotation contract: standardized ordering, numbering, metadata layout, and region formatting.
   - Issue descriptions should stay concrete: include measurable deltas, coordinates, or explicit unmatched-region facts whenever available.
   - The report viewer must preserve the source aspect ratio: baseline width `750px`, `height: auto`, `object-fit: contain`, and no fixed image height.

## OCR Notes

`pytesseract` is optional at runtime, but the Python package is included in `requirements.txt` so the code path is ready.

For full text checks, the machine also needs the native Tesseract binary in `PATH`.

Examples:

- macOS: `brew install tesseract`
- Ubuntu: `sudo apt-get install tesseract-ocr`

If Tesseract is missing and `--ocr auto` is used, the script downgrades to heuristic text checks instead of failing.

## Tuning Knobs

- `--color-tolerance`
  - Lower values catch smaller color drift.
  - Higher values ignore antialiasing and subtle rendering differences.
- `--min-region-area`
  - Raise this to ignore tiny noise.
  - Lower this to catch icon-level issues.
- `--max-side`
  - Caps image size before alignment/diffing. Higher values keep more detail but cost more CPU.
- `--skip-align`
  - Use for debugging when you want to inspect the raw preprocessed images.
- `--ignore-system-ui`
  - `auto` masks likely iOS/Android system UI bands on portrait mobile captures.
  - `on` forces those bands to be excluded.
  - `off` keeps every pixel in scope.

## Extension Points

Good next upgrades if the team wants stronger semantic detection:

- Replace heuristic text metrics with OCR + font inference models.
- Add template matching for known components such as buttons/cards/nav bars.
- Add DOM-assisted measurements when a browser automation step can export layout metadata alongside screenshots.
- Add multi-state batches so one report can compare several breakpoints or interaction states.

## Latency Discipline

- Prefer one authoritative acquisition path over multiple speculative fallbacks.
- Fail fast on missing design inputs instead of spending extra minutes on indirect recovery.
- The biggest latency win comes from avoiding wasted orchestration, not from weakening the diff heuristics.
