# rerun-viewer-validation

Agent skill for proving what the Rerun viewer rendered — pixel evidence over logs.
The skill itself lives in [`SKILL.md`](SKILL.md) (with `scripts/`, `references/`,
`agents/`); this README holds maintainer notes that don't belong in the packaged
skill.

## Packaging

- `recipe.yaml` builds the `agent-skill-rerun-viewer-validation` noarch conda
  package. Package **version tracks the Rerun line the skill targets** (parity
  with `run_constraints`); skill-only iterations bump `build.number`;
  retargeting a new Rerun line bumps the version and resets the number.
- `run:` carries real dependencies (ffmpeg); `run_constraints:` expresses the
  Rerun compatibility floor without forcing an install.

## History

- Build 4 folded in the draft `rerun-rrd-publish` skill (my-skill-forge PR #46, Rerun 0.37): the catalog segment
  export became `scripts/catalog_export.py`, the Hugging Face upload and app.rerun.io link became the "Public share"
  section of `references/pages.md`. Its join and trim script was dropped: `rrd split`, `rrd_check.py restore` and
  `rrd merge` do the same on 0.42.
- 0.44.0 build 2 made hosting general, like `html-artifacts` 0.0.8: hosts, people and paths of one setup live in the
  publishing doc that the user's agent rules point to (the fleet's is agent-fleet `docs/html-artifacts-publishing.md`),
  and a page with no host shows a plain `<video poster>`. A recipe test fails the build if those names come back.
- 0.46.1 retargeted Rerun 0.46.1 (stock rerun-sdk and the canonical viewer): `catalog_export.py` reads the
  blueprint id from the `RegisteredBlueprint` that `default_blueprint()` returns since 0.46, the Python proof uses
  `rr.Viewer`, `references/mcp.md` names the `viewer_*` and `ui_*` tools of 0.44+, and `references/web.md` the camelCase
  JS API of 0.43+. The 0.42 fallbacks stay.

## Open investigations

### Large-recording embeds via OSS catalog server (blocked upstream, 2026-07-06)

The web-embed branch gates recordings at a few hundred MB because the WASM
viewer holds the whole `.rrd` in memory. A possible way out is registering the
recording on an OSS catalog server and pointing the viewer at the segment URL,
so it streams instead of downloading (pattern from
[rerun-io/so100-hackathon](https://github.com/rerun-io/so100-hackathon)'s
`tools/apps/dataset_collector.py`):

```bash
rerun server --cors-allow-origin '<viewer-origin>'   # default allows only localhost + rerun.io
```

```python
client = rr.catalog.CatalogClient("rerun+http://127.0.0.1:51234")  # RERUN_INSECURE_SKIP_HOST_CHECK=1
dataset = client.create_dataset("recordings", exist_ok=True)
segs = dataset.register([path.as_uri()]).wait().segment_ids
url = dataset.segment_url(segs[0])
```

Status from a 751 MB test (assembly101 episode, rerun 0.34.0):

- Registration is instant (~1.3 s — lazy indexing, no upfront ingest).
- The **native** viewer connects and browses the dataset/segment fine.
- The **WASM** viewer fails connection verification with
  `missing grpc-status trailer` in *every* topology — including same-machine
  plain-http against the rerun binary's own `--serve-web` viewer, and the
  exact so100-hackathon pattern (npm `@rerun-io/web-viewer@0.34.0` served
  same-origin, JS-API `viewer.open(segment_url)`), replicated verbatim.
  Definitive isolation: a plain `fetch` of the WhoAmI endpoint *in the failing
  page's own JS* returns all 29 bytes **including the 0x80 trailer frame**
  (`grpc-status:0`) — the bytes reach the JS boundary intact, so the bug is in
  the WASM viewer's grpc-web response parsing (re_grpc_client /
  tonic-web-wasm-client path). **Upstream viewer bug**, not infrastructure.
  No matching rerun-io/rerun issue as of 2026-07-06; full evidence chain +
  issue draft: `~/0Dev/personal/grpc-web-trailer-bug/ISSUE_DRAFT.md`.
- Even once fixed, two more hurdles: `tailscale serve` truncates gRPC streams
  in both tcp+TLS and https-proxy modes (tailnet transport would need a
  gRPC-aware proxy), and the OSS server is in-memory (1.6 GB RSS after serving
  the 751 MB recording), so it has its own ceiling.

When the upstream issue is fixed and the path is validated end-to-end, promote
the recipe into `references/pages.md` and lift the size guidance accordingly.
For pages (2026-11): a catalog URL also needs `--cors-allow-origin <page origin>`,
TLS through `tailscale serve` and a long keep-alive, and dataset ids change on
every server restart, so permanent pages carry no catalog URLs.
