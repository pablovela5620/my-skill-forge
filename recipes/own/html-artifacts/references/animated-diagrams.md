# Animated diagrams beside real Rerun views

The standard for every explainer, pipeline, architecture, profile and results page. Read it before step 3 of
SKILL.md for those pages. Reference pages (open them at 1400 px and 390 px before you build one):
`handtrack/training-architecture.html` (the main one), `handtrack/training-profile.html`,
`handtrack/detnet-demo.html`, and the public SOG page `https://rerun-io.github.io/examples-monorepo/sog/`.

Shared code: [assets/motion.css](../assets/motion.css) (after `rerun.css`) and [assets/motion.js](../assets/motion.js)
(inline at the end of `<body>`). Paste both into the page; the page stays one file.

## The pair: a drawn figure and the real view

Each section about data shows two things side by side or one above the other:

1. **The drawn figure**, animated: the mechanism (the stages, the layers, the fetch, the shape of a tensor).
2. **The real view**: a Rerun viewer capture, a video of the timeline, or the opt-in live viewer, from the real
   `.rrd`. The `rerun-viewer-validation` skill decides still, video or viewer and the size budget.

The drawn figure says how it works; the real view proves it. A page about Rerun data with only drawn figures is not
done. Never draw an imitation of the viewer (visual-first.md).

## Page layout

- **Top media first.** Under the title and a two-line lead, the result as real Rerun media: tabs
  `[Video | Try it live]` when a recording exists, else one capture. No later section repeats what the top media shows.
- **Feature sections** (`.feat`): the text column (`.fh`: `.kick` eyebrow, `h2`, at most three short lines, API or
  docs links) beside the figure column (`.fb`), 270 px + figure from 1024 px, stacked below.
- **One "aha" line** (`.aha`) under a figure when there is one surprising fact: one or two sentences, real numbers.
- **Captions** say how to read the figure: what moves, what each colour means, what the real view shows.

## Motion rules

- **Motion explains data flow.** Animate what happens to the data, in the order it happens: nodes appear in pipeline
  order, then the edges draw from source to target, then the data moves along them. A section heading, a card or a
  paragraph never animates.
- **One-shot build, then still.** A figure builds once, when it first scrolls into view (`.play`), in about 1-3 s,
  and ends in its final state. The final state is a complete, readable figure: screenshots and reduced motion show it.
- **Loops only for steady flow** (packets on an edge, a queue that fills and drains). At most one or two looping
  elements per figure; they pause while the figure is off screen (`.paused`).
- **JS cycles** (stepping through stills, highlighting rows) run a fixed number of rounds (two), then stop.
- **Timing:** `--ease: cubic-bezier(.16,1,.3,1)`; 0.4-0.8 s per element; stagger 70-180 ms with an order variable
  (`style="--i:2"`) and `animation-delay: calc(var(--i) * 160ms)`; edges start after their nodes.
- **Transforms and opacity only** (`transform`, `opacity`, `stroke-dashoffset`): no animated layout, filters or
  shadows on big areas. Set `transform-box: fill-box` on scaled SVG parts.
- **Reduced motion:** every animation lives inside `@media (prefers-reduced-motion: no-preference)`, so with
  `reduce` the page shows the final state; motion.js adds `.play` at once and starts no video. Looping packets are
  hidden.
- **Controls:** a figure with a toggle (for example two input sizes) replays its build on change; a `data-replay`
  button may replay it. Controls are 44 px and keyboard reachable.

## Classes (motion.css)

| Class | On | Does |
|---|---|---|
| `.viz` | the figure box | motion.js adds `.play` once on view, `.paused` off screen |
| `.m-land` | a node, card, row | rises 10 px and fades in, in `--i` order |
| `.m-pop` | an SVG node | scales up from its centre |
| `.m-fade` | a label, an annotation | fades in |
| `.m-draw` | an SVG `<path pathLength="1">` edge | draws from source to target, after the nodes |
| `.m-grow-x` | a bar | grows from the left |
| `.m-flow` | an edge | dashes move along it (loop) |
| `.m-pulse` | a small dot at an edge's start | moves `--dx`/`--dy` along the edge (loop) |

## SVG diagram conventions

- One `viewBox` sized to the figure; text stays `<text>` (live, ≥ 11 px at 390 px). On a phone, draw a second,
  taller SVG and switch with a media query, as for charts (visual-first.md).
- Node: a rounded rect (`rx="8"`), `--rr-panel` fill, 1 px `--rr-border-strong` stroke, mono label, one line with a
  real number or shape (`[3, 480, 640]`, `11,231 segments`), a Tabler icon from icon-vocabulary.md. An icon inside an
  SVG sits in `<g fill="none" stroke="currentColor" stroke-width="1.5">`; without it the paths fill black.
- Edges: 1.5 px `--rr-dim` lines with a small solid head; the active path in the accent.
- Colour has one meaning per page (visual-first.md). The accent marks data that moves.
- A real Rerun thumbnail may sit inside a node (`<image>` or an HTML node): one view, shot on its own.

## Example: a three-stage pipeline

```html
<figure class="viz" role="img" aria-label="Frames go through stage A, B and C">
  <svg viewBox="0 0 760 150">
    <g class="m-pop" style="--i:0"><rect x="10" y="40" width="200" height="70" rx="8"/><text x="110" y="80">A</text></g>
    <path class="m-draw" style="--i:0" pathLength="1" d="M210 75H275" marker-end="url(#head)"/>
    <circle class="m-pulse" style="--i:0;--dx:60px" cx="212" cy="75" r="4"/>
    …
  </svg>
</figure>
```

## Media tabs: [Video | Try it live]

Markup (motion.js gives the ARIA tab behaviour, arrow keys, and `#live` deep links):

```html
<div class="rr-tablist" role="tablist" aria-label="Media">
  <button type="button" role="tab" id="tab-video" aria-controls="panel-video" aria-selected="true">
    <svg …movie…/><span class="rr-tab-t"><span class="rr-tab-1">Video</span><span class="rr-tab-2">recorded run · 6 s loop</span></span></button>
  <button type="button" role="tab" id="tab-live" aria-controls="panel-live" aria-selected="false" tabindex="-1" data-hash="live">
    <svg …device-desktop…/><span class="rr-tab-t"><span class="rr-tab-1">Try it live</span><span class="rr-tab-2">Rerun viewer · 4 MB</span></span></button>
</div>
<div class="rr-tabpanel" role="tabpanel" id="panel-video" aria-labelledby="tab-video">
  <video data-autoplay poster="run.poster.jpg"><source src="run.av1.mp4" type='video/mp4; codecs="av01.0.05M.08"'><source src="run.h264.mp4" type="video/mp4"></video>
</div>
<div class="rr-tabpanel" role="tabpanel" id="panel-live" aria-labelledby="tab-live" hidden>
  <figure class="rr-embed" data-rrd="run.rrd" data-rbl="run.rbl" data-poster="run.poster.jpg" data-version="…">…</figure>
</div>
```

- Both tabs are one control: the same size, an icon and a two-line label (name, then what it is and its size).
  Selected = accent fill; the other = accent outline.
- `video[data-autoplay]` plays muted, looped and inline while on screen and in the open tab; it pauses off screen and
  on a tab switch. With reduced motion or Save-Data it does not autoplay and loads nothing (`preload="none"`).
- `#live` opens the live tab without loading the viewer. The viewer loads only on its own button (embed.js).
- A viewer control (for example "Stop spinning / Spin") acts through the viewer (open another blueprint), never by
  faking the picture.
- Name the viewer that drew the picture: a custom visualizer by its name, not only "Rerun 0.44".

## Performance limits

- At most about 30 animated elements per figure and 25 `@keyframes` per page; reuse the motion.css ones.
- No `requestAnimationFrame` loop for what CSS can do; a JS loop pauses off screen and honours reduced motion.
- Total page weight before any tap: within the poster and video budget of `rerun-viewer-validation`.

## Verify

- `check-artifact.mjs` counts infinite animations under reduced motion: the count must be 0.
- Read a screenshot taken after the build (the final state) at each size, and one mid-build at 1400 px.
- In GPU Chrome, check that the video plays, pauses off screen and on a tab switch, and that `#live` opens the live
  tab with no viewer request until Load.
