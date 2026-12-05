# Publishing

The *host* is where the user opens the page. Your agent rules (AGENTS.md / CLAUDE.md) name it, and the publishing doc
they point to gives its details: where files go, how they get there, the URL to give, and the shared Rerun viewer. The
rules here apply on every host. When your rules name no host, serve the page from a local server
([Local fallback](#local-fallback)).

## Every publish

- Put `<link rel="icon" href="data:,">` in every page, so the console check has no favicon 404.
- Before the first publish, check that the target path is free: overwrite another artifact only when the user asks;
  on a collision add a short ID to the name. Republishing your own page while it is in progress is expected;
  overwriting a finished page or another agent's page needs the user's OK.
- After publishing, prove the served file is yours: `curl -fsS <url> | sha256sum` against `sha256sum <local file>`,
  then run the checker on the URL.
- **Live-content check:** check the content the user will see, not only a 200. Grep the live page for a string only
  your change contains. Browsers and caching servers can show an old copy; when the change is visual, send a
  cache-busting link (`<url>?v=<short-hash>`) so the user does not judge the old version.
- Publish a folder (a page with its `media/`, or a set of pages) as one unit, with readable modes (`chmod -R a+rX`).
  When several agents publish the same folder, serialise the build and publish with one `flock` lock file.

## Local fallback

1. Write the page outside any repo, to `/tmp/html-artifacts/<project>/<name>.html`.
2. Start your own server; it is yours alone, so no other agent stops it. The bundled `scripts/serve.py` (Python 3.12+,
   standard library) answers Range requests, which Safari needs to play video, binds `127.0.0.1`, takes a free port,
   and prints its base URL on the first line:

   ```bash
   S=$(mktemp -d /tmp/html-artifacts-serve.XXXXXX)
   nohup python3 -u <skill-dir>/scripts/serve.py /tmp/html-artifacts > "$S/log" 2>&1 &
   echo $! > "$S/pid"
   sleep 1; head -1 "$S/log"    # http://127.0.0.1:<port>/
   ```

   Keep `$S` in your notes: its `pid` and the port in its `log` are how you reach and stop your server.
3. The live URL is `http://127.0.0.1:<port>/<project>/<name>.html`. It opens only on this machine: a user on another
   machine needs a host, or a copy of the folder.
4. When the user is done with the page, stop your server by its PID (`kill "$(cat "$S/pid")"`), check with
   `ps -p "$(cat "$S/pid")"` that it is gone, then `rm -r "$S"`. The file stays; the URL stops.

With the local server, these done conditions change:

- **Live URL** is the local URL: the badge check, the live-content check, the checker and `--final` run against it,
  and the sha256 match compares the file the local server serves with your build.
- **Collision check** is `test -e` on the local path.
- **Rerun recordings** have no live viewer: no `.rr-embed`, no "Try it live" tab. Show the recording as a plain
  `<video preload="none" poster>` (the video panel markup in [animated-diagrams.md](animated-diagrams.md)), with the
  video and poster files from the `rerun-viewer-validation` skill. The checker then lists no requests that leave the
  page's origin.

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
browser checks of an embedded viewer.
