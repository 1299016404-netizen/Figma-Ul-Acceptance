---
name: cheek-ui
description: Use when a designer, PM, or frontend engineer needs automated UI acceptance for a Figma design versus a built page. This skill prioritizes the desktop Figma MCP service for design acquisition, then compares the authoritative Figma screenshot against an implementation screenshot and generates an interactive HTML diff report.
---

# cheek ui

## Overview

This skill turns a Figma export and a real page screenshot into a design-acceptance report that designers can click through. It is optimized for “还原验收”, visual regression triage, and finding the exact region where implementation drifted from the design.

## Fast Path

Every run must use the shortest authoritative path:

1. If the user already provided a local design image, use it directly.
2. If the user provided a Figma URL or node ID, call the desktop Figma MCP service first.
   - First call `get_design_context` for the exact node.
   - Then call `get_screenshot`.
   - Save or materialize that screenshot as the local `design.png` input for the audit.
3. Only after both `design.png` and `actual.png` exist locally should the audit script run.

This MCP-first path is mandatory because it is both the fastest valid source and the most accurate baseline.

## Hard Rules

- Do not search browser caches, desktop-app caches, or unrelated local storage to recover the design image.
- Do not fall back to browser login flows, web scraping, or manual page exploration before trying desktop Figma MCP.
- Do not reconstruct, redraw, or approximate the design image unless the user explicitly asks for a non-authoritative fallback.
- If the desktop Figma MCP screenshot cannot be materialized promptly, stop and ask the user for an exported PNG instead of continuing down slower side paths.
- Accuracy takes priority over “trying everything”. A missing authoritative design image is a blocker, not a cue to improvise.

## Use This Skill When

- The user asks for Figma 设计稿与开发页自动比对 / UI 自动验收 / 视觉回归找差异.
- The inputs are screenshots, PNGs, JPGs, or a Figma node that can be exported to an image first.
- The desired output is an HTML report with highlighted diffs and issue details.

## Workflow

1. Resolve the reference image with the fast path.
   - If the user already gave a local design image path, use it directly.
   - If the user gave a Figma URL or node ID, use desktop Figma MCP first: `get_design_context` -> `get_screenshot`.
   - Materialize the Figma screenshot to a local file before continuing.
   - If that materialization fails, stop and ask for an exported PNG.
2. Resolve the implementation image.
   - Use the local screenshot path the user supplied.
   - If the implementation screenshot does not exist locally, stop and ask for it.
3. Run the audit script.
   - Install dependencies if needed:
   - `python3 -m pip install -r <skill-dir>/requirements.txt`
   - Generate a report:
   - `python3 <skill-dir>/run_ui_acceptance.py --design /abs/path/design.png --actual /abs/path/page.png --output /abs/path/out-dir`
4. Inspect the artifacts.
   - The script writes `report.html`, `report.json`, `aligned-actual.png`, `diff-mask.png`, and `overlay.png`.
   - Open `report.html` first. It is self-contained and embeds the compared images.
   - `overlay.png` is a transparent comparison layer, not a heatmap. It uses a fixed blend of `design 60% / actual 40%`.
   - The report viewer keeps every image at a baseline width of `750px` with `height: auto` and `object-fit: contain`, so images stay proportional and are never stretched.
5. Tune and rerun when needed.
   - Use `--color-tolerance` for more or less sensitivity to color drift.
   - Use `--min-region-area` to suppress tiny noisy regions.
   - Use `--ignore-system-ui auto|on|off` to control whether mobile system UI such as iOS/Android status bars and bottom gesture areas are excluded from acceptance.
   - Use `--ocr auto|force|off` depending on whether OCR is available and whether text-content checks matter for this run.

## Failure Handling

- If the blocker is “design screenshot not available as a local file”, do not continue with comparison.
- Do not spend more time trying indirect recovery routes than the audit itself would take.
- The correct fail-fast response is: “desktop Figma MCP did not yield a local design image; please provide an exported PNG.”

## What The Script Detects

- Preprocessing: border cropping, mobile system-UI masking, and constrained similarity alignment.
- Layout: size drift, position drift, missing or extra blocks.
- Visual styling: color mismatch, generic visual-diff regions, approximate corner-radius mismatch.
- Typography: text line height drift, approximate glyph spacing drift, ink-density drift as a font-weight proxy.
- Spacing: line-gap mismatch and container padding drift around detected text blocks.
- Content: OCR-based text mismatch when Tesseract is available; otherwise a fallback “possible truncation/wrap anomaly” heuristic.

## Command Reference

Basic run:

```bash
python3 <skill-dir>/run_ui_acceptance.py \
  --design /abs/path/figma-export.png \
  --actual /abs/path/dev-screenshot.png \
  --output /abs/path/ui-audit-home \
  --ignore-system-ui auto
```

Higher-sensitivity run:

```bash
python3 <skill-dir>/run_ui_acceptance.py \
  --design /abs/path/figma-export.png \
  --actual /abs/path/dev-screenshot.png \
  --output /abs/path/ui-audit-home \
  --color-tolerance 12 \
  --min-region-area 48 \
  --ignore-system-ui on \
  --ocr force
```

## Notes

- The fastest accurate path is always: local design image or desktop Figma MCP screenshot. Anything else is a fallback and should be treated as slower and less trustworthy.
- The difference heatmap path has been removed. Overlay output is now a fixed 60% transparent design-over-actual blend so edges remain readable.
- OCR-based text checks are optional. The script works without OCR, but content-level text comparison becomes heuristic only.
- The old perspective warp path was removed because it could introduce visible tilt. The current aligner only uses constrained similarity transforms plus small translation refinement.
- Mobile system UI is excluded from comparison when detected, including iOS/Android top status bars and bottom Home Indicator / Gesture Navigation areas.
- Issue annotation must stay standardized: fixed issue ordering, fixed numbering, fixed card structure, and consistent highlight styling.
- If you edit the HTML report UI, keep image rendering constrained to a `750px` baseline width with `height: auto`; do not introduce fixed-height image containers or any styling that can distort the aspect ratio.
- When you change issue generation, keep titles and summaries concrete. Avoid vague labels when exact deltas, coordinates, or unmatched-region details are available.
- If you need to adjust the heuristics or extend the issue taxonomy, read [pipeline.md](pipeline.md) before patching the script.
