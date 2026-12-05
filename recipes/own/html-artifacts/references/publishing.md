# Publishing

The *host* is where the user opens the page. Your agent rules (AGENTS.md / CLAUDE.md) name it, and the publishing doc
they point to gives its details: where files go, how they get there, the URL to give, and the shared Rerun viewer. The
rules here apply on every host; with no host, publish locally ([Local fallback](#local-fallback)).

## Every publish

- Put `<link rel="icon" href="data:,">` in every page, so the console check has no favicon 404.
- Before you publish, check that the target path is free: overwrite another artifact only when the user asks; on a
  collision add a short ID to the name.
- After publishing, prove the served file is yours: `curl -fsS <url> | sha256sum` against `sha256sum <local file>`,
  then run the checker on the URL.
- Publish iteratively: the first publish happens as soon as a skeleton exists (with the work-in-progress badge), then
  after every section or meaningful change, with the live-content check after each one; the final publish removes the
  badge. Republishing your own page while it is in progress is expected; overwriting a finished page or another
  agent's page needs the user's OK.
- **Live-content check:** check the content the user will see, not only a 200. Grep the live page for a string only
  your change contains. Browsers and caching servers can show an old copy; when the change is visual, send a
  cache-busting link (`<url>?v=<short-hash>`) so the user does not judge the old version.
- Publish a folder (a page with its `media/`, or a set of pages) as one unit, with readable modes (`chmod -R a+rX`).
  When several agents publish the same folder, serialise the build and publish with one `flock` lock file.
- Link a folder as `<dir>/` (or `./`), not `<dir>/index.html`.

## Local fallback

When your agent rules name no host, the host is a static server on your own machine:

1. Write the page outside any repo, to `/tmp/html-artifacts/<project>/<name>.html`.
2. Serve the folder on localhost in the background and note the PID. Any static server works; with Python:
   `python3 -m http.server <free port> --bind 127.0.0.1 --directory /tmp/html-artifacts`.
3. The live URL is `http://127.0.0.1:<port>/<project>/<name>.html`. Give the user that URL, or the file path when
   they open the page on another machine.
4. When the user is done with the page, stop the server by its PID.

These done conditions change with no host:

- **Live URL** (steps 2, 3 and 5 of SKILL.md) is the local URL. The badge check, the live-content check, the checker
  and `--final` run against it, and the sha256 match compares the file the local server serves with your build.
- **Collision check** is `test -e` on the local path.
- **Rerun recordings** use the video and poster medium of the `rerun-viewer-validation` skill and no live viewer: no
  `.rr-embed`, no "Try it live" tab. The checker then lists no requests that leave the page's origin.

## Check sizes

Check every page, app and embedded viewer at these CSS sizes:

| Device | Size |
|---|---|
| Desktop | 1400 px wide |
| iPad mini landscape | 1133x744 |
| iPad mini portrait | 744x1133 |
| Phone | 390 px wide |

At each size: no horizontal scroll, readable text and panel titles, the Rerun
viewer fits its box (full-screen apps: no page scroll), touch targets of at
least 44x44 px. Keep the layout fluid from 700 to 1200 px; the iPad mini 8
viewport can differ a little from 744/1133, so do not tune to one number.

## Rerun recordings in a page

Follow the `rerun-viewer-validation` skill: `references/pages.md` for the medium (still, video or viewer), the size
budget for a 10 Mbps reader, slicing, versions, the `embed.js` markup and other origins; `references/web.md` for the
browser checks of an embedded viewer. A live viewer needs the shared Rerun viewer and `embed.js` that your host
serves, as its publishing doc describes. With no host, use the video and poster medium only.
