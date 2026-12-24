"""Moves data between your PC and the deployed site. Standard library and the fly CLI only.

    python3 deploy/sync.py push RECORDING_ID ... [--games 1 3] [--dry-run]
    python3 deploy/sync.py pull

push sends the files the analysis makes. It never deletes, and never touches what members write on
the site: corrections (edits.json, sent only if the site has none), feedback and requests.
pull backs those up to deploy/backups/ and copies them into api/data.

The same file runs on the server (server-apply, server-collect).
"""

from __future__ import annotations

import argparse
import json
import os
import re
import secrets
import subprocess
import tarfile
import tempfile
from collections import Counter
from datetime import datetime
from pathlib import Path

HERE = Path(__file__).resolve().parent
DATA = HERE.parent / "api" / "data"
GAME_FILES = ("review_draft.json", "review_positions.json", "review_tracks.json",
              "roster.json", "roster.png", "source.json", "meta.json")
SEED = "edits.json"  # the server's once it has one
_PUSHED = "|".join(re.escape(n) for n in (*GAME_FILES, SEED))
PUSHABLE = re.compile(rf"[0-9a-z]+/(recording\.json|games/[0-9]+/({_PUSHED}))")
PULLABLE = re.compile(r"requests\.json|[0-9a-z]+/games/[0-9]+/(edits|report_feedback)\.json")


def push_list(data: Path, rids: list[str], games: list[int] | None = None) -> list[tuple[str, Path]]:
    """(name on the server, local file) for the chosen recordings, all their games or only those
    numbers. Only listed names."""
    out = []
    for rid in rids:
        rec = data / rid / "recording.json"
        if not re.fullmatch(r"[0-9a-z]+", rid) or not rec.is_file():
            raise SystemExit(f"no recording {rid!r} in {data}")
        out.append((f"{rid}/recording.json", rec))
        for game in sorted((data / rid / "games").glob("*"), key=lambda p: (len(p.name), p.name)):
            if not game.name.isdecimal() or not (game / "review_draft.json").is_file():
                continue  # not processed: no report to show
            if games and int(game.name) not in games:
                continue
            out += [(f"{rid}/games/{game.name}/{name}", game / name)
                    for name in (*GAME_FILES, SEED) if (game / name).is_file()]
    return out


def bundle(files: list[tuple[str, Path]], tar: Path) -> None:
    with tarfile.open(tar, "w") as t:
        for name, path in files:
            t.add(path, arcname=name, recursive=False)


def members(tar: Path, allowed: re.Pattern) -> list[tuple[str, bytes, float]]:
    """(name, content, mtime) of every file in the tar; refuses the whole tar on any other name."""
    with tarfile.open(tar) as t:
        out = []
        for m in t.getmembers():
            if not (m.isfile() and allowed.fullmatch(m.name)):
                raise SystemExit(f"unexpected file in the bundle: {m.name!r}")
            out.append((m.name, t.extractfile(m).read(), m.mtime))
    return out


def write(path: Path, content: bytes, only_new: bool = False) -> bool:
    """Whole file or nothing. only_new: False (and nothing written) if it already exists."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{secrets.token_hex(4)}.tmp")
    tmp.write_bytes(content)
    try:
        if only_new:
            os.link(tmp, path)  # fails if the site wrote one meanwhile
        else:
            os.replace(tmp, path)
        return True
    except FileExistsError:
        return False
    finally:
        tmp.unlink(missing_ok=True)


# -- on the server ------------------------------------------------------------------------


def server_apply(tar: Path, data: Path) -> list[str]:
    log = []
    owner = data.stat()
    for name, content, mtime in members(tar, PUSHABLE):
        path = data / name
        seed = path.name == SEED
        if not write(path, content, only_new=seed):
            log.append(f"kept the site's {name}")
            continue
        if not seed:
            os.utime(path, (mtime, mtime))  # the home page sorts recordings by this
        if os.geteuid() == 0:  # fly ssh is root; the site runs as another user and must write here
            for p in (path, *path.parents):
                if p == data:
                    break
                os.chown(p, owner.st_uid, owner.st_gid)
        log.append(f"wrote {name}")
    return log


def server_collect(data: Path, tar: Path) -> None:
    found = sorted(p for p in data.rglob("*.json")
                   if PULLABLE.fullmatch(p.relative_to(data).as_posix()))
    bundle([(p.relative_to(data).as_posix(), p) for p in found], tar)


# -- on the PC  ---------------------------------------------------------------------------


def missing_on_server(local: bytes, server: bytes) -> int:
    """How many entries of the local list the server's list does not have."""
    def count(raw: bytes) -> Counter:
        return Counter(json.dumps(e, sort_keys=True) for e in json.loads(raw))

    return sum((count(local) - count(server)).values())


def take_pulled(tar: Path, data: Path, backup: Path) -> list[str]:
    files = members(tar, PULLABLE)
    for name, content, _ in files:  # back up everything before changing anything
        write(backup / name, content)
    log = [f"backed up {len(files)} file(s) to {backup}"]
    for name, content, _ in files:
        local = data / name
        if not local.parent.is_dir():
            log.append(f"not copied, no such folder here: {name}")
        elif local.is_file() and (lost := missing_on_server(local.read_bytes(), content)):
            other = local.with_name(f"{local.stem}.server.json")
            write(other, content)
            log.append(f"KEPT local {name}: it has {lost} entries the site does not. "
                       f"The site's copy is {other}")
        else:
            write(local, content)
            log.append(f"updated {name}")
    return log


class Fly:
    """Runs this file on the site's machine through the fly CLI."""

    def __init__(self, app: str | None):
        self.where = ["-a", app] if app else ["-c", str(HERE / "fly.toml")]

    def _fly(self, *args: str) -> str:
        done = subprocess.run(["fly", "ssh", *args, *self.where], check=True,
                              stdout=subprocess.PIPE, text=True)
        return done.stdout

    def _script(self) -> str:
        remote = f"/tmp/sync-{secrets.token_hex(6)}.py"  # sftp put never overwrites
        self._fly("sftp", "put", str(Path(__file__).resolve()), remote)
        return remote

    def _run(self, command: str) -> str:
        return self._fly("console", "-C", command)

    def push(self, tar: Path) -> str:
        script = self._script()
        remote = script.replace(".py", ".tar")
        self._fly("sftp", "put", str(tar), remote)
        out = self._run(f"/usr/local/bin/python {script} server-apply {remote} /data")
        self._run(f"rm -f {script} {remote}")
        return out

    def pull(self, tar: Path) -> None:
        script = self._script()
        remote = script.replace(".py", ".tar")
        self._run(f"/usr/local/bin/python {script} server-collect /data {remote}")
        self._fly("sftp", "get", remote, str(tar))
        self._run(f"rm -f {script} {remote}")


def push(data: Path, rids: list[str], transport, dry_run: bool = False,
         games: list[int] | None = None) -> None:
    files = push_list(data, rids, games)
    total = 0
    for name, path in files:
        size = path.stat().st_size
        total += size
        note = "  (only if the site has none)" if path.name == SEED else ""
        print(f"{size:>11,}  {name}{note}")
    print(f"{total:>11,}  bytes in {len(files)} files")
    if dry_run:
        print("dry run: nothing sent")
        return
    with tempfile.TemporaryDirectory() as tmp:
        tar = Path(tmp) / "push.tar"
        bundle(files, tar)
        print(transport.push(tar), end="")


def pull(data: Path, backups: Path, transport) -> None:
    with tempfile.TemporaryDirectory() as tmp:
        tar = Path(tmp) / "pull.tar"
        transport.pull(tar)
        backup = backups / datetime.now().strftime("%Y-%m-%d_%H%M%S")
        print("\n".join(take_pulled(tar, data, backup)))


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("push")
    p.add_argument("recordings", nargs="+")
    p.add_argument("--games", nargs="+", type=int, help="only these games (default: all)")
    p.add_argument("--dry-run", action="store_true")
    q = sub.add_parser("pull")
    for s in (p, q):
        s.add_argument("--app", help="fly app name (default: the one in deploy/fly.toml)")
        s.add_argument("--data", type=Path, default=DATA)
    for name, args in (("server-apply", ("tar", "data")), ("server-collect", ("data", "tar"))):
        s = sub.add_parser(name)
        for a in args:
            s.add_argument(a, type=Path)
    a = ap.parse_args(argv)
    if a.cmd == "push":
        push(a.data, a.recordings, Fly(a.app), a.dry_run, a.games)
    elif a.cmd == "pull":
        pull(a.data, HERE / "backups", Fly(a.app))
    elif a.cmd == "server-apply":
        print("\n".join(server_apply(a.tar, a.data)))
    else:
        server_collect(a.data, a.tar)


if __name__ == "__main__":
    main()
