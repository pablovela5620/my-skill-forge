# Rerun catalogs on the fleet

Disclosed reference for the [`fleet`](../SKILL.md) skill. Read it before you
start a catalog server, register data on a standing catalog, or stop, restart
or replace any catalog.

A catalog keeps its whole index in memory. A server registers nothing by
itself, so every start begins empty.

## The standing catalogs

| Host | Unit | Address from another host | MemoryMax |
|---|---|---|---|
| pablo-dl-server | `rerun-catalog@51235` | `rerun+http://pablo-dl-server:51235` | 64G |
| dgx-spark | `rerun-catalog@51235` | `rerun+http://dgx-spark:51235` | 32G |
| dgx-spark | `rerun-catalog@9876` | `rerun+http://dgx-spark:9876` | 40G |

On the host itself, use `rerun+http://127.0.0.1:<port>`. Docker containers on
the host use `rerun+http://host.docker.internal:<port>`. Port 51235 is the
default in examples-monorepo code. Spark :9876 serves bhuman-data and the
agent traces; its clients are the Macs and the `bhuman-browse` container.

Each is a systemd user unit made from one template,
`~/agent-fleet/config/systemd/rerun-catalog@.service`. It runs
`rerun-canonical server --host 0.0.0.0` from the fleet `rerun-canonical`
env. `~/agent-fleet/config/rerun-catalog/standing.toml` lists the hosts,
ports and limits. Sync installs and updates the unit files only.

These are the default for every task: read, browse and train on them.

## Lifecycle: Pablo's word

Pablo owns the standing catalogs. Enable, start, stop, restart, replace, and
unregister, rename or `REPLACE` entries only when Pablo says so for that
action. Stop a catalog by its unit (`systemctl --user stop rerun-catalog@<port>`).
A kill by process name hits every catalog on the host.

**A restart drops every registration.** This includes the automatic restart
after an out-of-memory kill. After a restart, clients see an empty catalog
and new entry IDs.

## Register data

Registration is a separate step that you do by hand or with your own script.
The unit does not do it.

1. Check that the files are final. A registered `.rrd` is immutable: to
   change it, write a new file and register that.
2. Check `dataset_names()` first. `create_dataset(exist_ok=True)` silently
   joins a dataset of the same name.
3. Register with a script you keep in your project, so you can run it again.
   For example, `register_measured.py` with a `layers.json` registered 12
   layers (57,020 files) on dl-server in 175 s.
4. Before you rely on your data, check that the catalog has not restarted
   since you registered:
   `systemctl --user show rerun-catalog@<port> -p ActiveEnterTimestamp`.
   If it is newer than your registration, register again.

## Memory limits

Each `MemoryMax` is a hard limit set well above the normal peak, with
`MemorySwapMax=0`:

- The limit counts page cache. The kernel reclaims page cache first, so only
  heap growth past the limit kills the catalog.
- A kill restarts the catalog empty. Whoever registered must register again.
- No `MemoryHigh`: it would trim the page cache that speeds up NAS reads.
- dl-server 64G: 12 layers and training gave a 23.8 GiB heap, plus 49.7 GiB
  of page cache in the cgroup.
- Spark 32G and 40G: the Spark's RAM and GPU memory are one pool, so the
  limits leave room for GPU jobs. The old stock :9876 peaked at 33.7 GiB,
  with 14.8 GiB of swap.

## Throwaway catalogs

Start a throwaway only for one of these:

- a test or smoke run (its files get rewritten);
- a memory or speed measurement, or an A/B;
- a different server version or binary;
- work that unregisters, renames or replaces entries;
- data in scratch that will be deleted.

In Python tests, use `rr.server.Server(port=0)` in a `with` block: no port,
no unit, no cleanup. Otherwise:

    systemd-run --user --collect --unit rerun-tmp-<purpose>-<port> \
      --setenv=CLAUDE_CODE_SESSION_ID="$CLAUDE_CODE_SESSION_ID" \
      -p RuntimeMaxSec=24h -p MemoryMax=16G -p MemorySwapMax=0 \
      -p LimitNOFILE=524288 \
      ~/.pixi/envs/rerun-canonical/bin/rerun-canonical server \
        --host 127.0.0.1 --port <port>

- Port: a free one in 51300-51399.
- `RuntimeMaxSec` is the lifetime: systemd stops the unit when it ends. If
  the job needs more, set a longer value, 7 days at most. Data that must stay
  longer belongs on a standing catalog.
- The `CLAUDE_CODE_SESSION_ID` tag lets the fleet `SessionEnd` hook stop the
  units of your Claude session when the session ends. Codex has no such
  hook; it relies on `RuntimeMaxSec`.
- When your task ends, stop the unit:
  `systemctl --user stop rerun-tmp-<purpose>-<port>`.
- List them: `systemctl --user list-units 'rerun-tmp-*'`.
- Bind 0.0.0.0 only when another host must connect.
- With a stock env, run the real binary
  (`<env>/lib/python3*/site-packages/rerun_cli/rerun server`), not the
  `<env>/bin/rerun` Python wrapper.
- Over non-interactive SSH, first run
  `export XDG_RUNTIME_DIR=/run/user/$(id -u)`.

## Find strays

`pixi run catalog-scan` in `~/agent-fleet` lists every running
`rerun … server` that is neither a standing unit nor a `rerun-tmp-*` unit
with a `RuntimeMaxSec`. It checks this machine and every fleet peer. It
reports only and stops nothing. Older units, such as dl-server's private
`rerun-agent-traces-51234`, appear in its list. Leave them as they are; their
fate is Pablo's call.
