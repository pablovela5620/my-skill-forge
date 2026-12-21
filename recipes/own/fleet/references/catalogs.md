# Rerun catalogs on the fleet

A catalog server keeps its whole index in memory and registers nothing by
itself: data is in it only because someone registered it since its last start.

## The standing catalogs

Use these by default for every task: read, browse and train on them.

| Host | Unit | Address from another host |
|---|---|---|
| pablo-dl-server | `rerun-catalog@51235` | `rerun+http://pablo-dl-server:51235` |
| dgx-spark | `rerun-catalog@9876` | `rerun+http://dgx-spark:9876` |

On the host itself, use `rerun+http://127.0.0.1:<port>`. Docker containers on
the host use `rerun+http://host.docker.internal:<port>`. Port 51235 is the
default in examples-monorepo code. Spark :9876 serves bhuman-data; its
clients are the Macs and the `bhuman-browse` container.
`rerun-catalog@9876` replaces the old Spark `rerun-catalog.service` on the
same port.

Spark :51235 is not a standing catalog: `rerun-dev-catalog` (stock 0.41) runs
there for its live clients. It holds the agent traces, the datasets
`agent-traces.<profile>` that the `retro` skill reads.

The table is the declared state in
`~/agent-fleet/config/rerun-catalog/standing.toml`, which also holds each
memory limit and its reason. A unit runs only after Pablo enables it, so
check before you use one:
`ssh <host> systemctl --user is-active rerun-catalog@<port>`.

Each unit comes from one template,
`~/agent-fleet/config/systemd/rerun-catalog@.service`, and runs
`rerun-canonical server --host 0.0.0.0` from the fleet `rerun-canonical` env.

## Lifecycle: Pablo's word

Pablo owns the standing catalogs. Enable, start, stop, restart, replace, and
unregister, rename or `REPLACE` entries only when Pablo says so for that
action. Sync installs and updates the unit files and does nothing more.

**A restart drops every registration**, the automatic restart after an
out-of-memory kill included. Clients then see an empty catalog and new entry
IDs, and whoever registered must register again.

Stop a catalog by its unit (`systemctl --user stop rerun-catalog@<port>`),
because a kill by process name hits every catalog on the host.

## Register data

Registration is your step, by hand or with your own script; the unit does
not do it.

1. Check that the files are final. A registered `.rrd` is immutable: to
   change it, write a new file and register that.
2. Check `dataset_names()` first. `create_dataset(exist_ok=True)` silently
   joins a dataset of the same name.
3. Register with a script you keep in your project, so you can run it again
   after a restart. Expect minutes for a large set: 12 layers (57,020 files)
   took 175 s on dl-server.

**Done when** `dataset_names()` lists your dataset and its segment count
matches the files you registered.

Later, before you rely on that data, check that the catalog has not
restarted since you registered:
`systemctl --user show rerun-catalog@<port> -p ActiveEnterTimestamp`. If the
timestamp is newer than your registration, register again.

## Memory limits

Each standing catalog has a hard `MemoryMax`, set well above its normal peak,
and `MemorySwapMax=0`. The limit counts page cache, but the kernel reclaims
page cache first, so only heap growth past the limit kills the catalog, and
the kill restarts it empty. The Spark limit is lower because the Spark's RAM
and GPU memory are one pool.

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
      -p MemoryMax=16G -p MemorySwapMax=0 -p LimitNOFILE=524288 \
      ~/.pixi/envs/rerun-canonical/bin/rerun-canonical server \
        --host 127.0.0.1 --port <port>

- Port: a free one in 51300-51399.
- The `CLAUDE_CODE_SESSION_ID` tag lets the fleet `SessionEnd` hook stop the
  units of your Claude session when the session ends. The hook is a safety
  net, not your cleanup; Codex has no such hook.
- Bind 0.0.0.0 only when another host must connect.
- With a stock env, run the real binary
  (`<env>/lib/python3*/site-packages/rerun_cli/rerun server`), not the
  `<env>/bin/rerun` Python wrapper: the wrapper exits on SIGTERM while its
  child keeps the port.
- Over non-interactive SSH, first run
  `export XDG_RUNTIME_DIR=/run/user/$(id -u)`.
- List them: `systemctl --user list-units 'rerun-tmp-*'`.

**Done when** the unit is stopped. Stop it as soon as you are done with it:
`systemctl --user stop rerun-tmp-<purpose>-<port>`. Data that must stay
belongs on a standing catalog.

## Find strays

`pixi run catalog-scan` in `~/agent-fleet` lists every running
`rerun … server` that is neither a standing unit nor a `rerun-tmp-*` unit,
on this machine and every fleet peer. It only reports. Older units, such as
dl-server's private `rerun-agent-traces-51234` and the Spark's
`rerun-dev-catalog`, appear in its list; leave them running, because their
fate is Pablo's call. The old Spark `rerun-catalog.service` appears until
`rerun-catalog@9876` replaces it.
