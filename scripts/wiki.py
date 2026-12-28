"""Check, compare and publish the website's wiki: the local wiki/ folder -> its Blob container.

    uv run scripts/wiki.py check            the local pages, with the rules the app reads them by
    uv run scripts/wiki.py diff [--full]    what differs from the Blob container
    uv run scripts/wiki.py push             upload, restart the app, verify what it loaded

`push` shows its plan and asks before writing; `--yes` answers for you and `--delete` removes
pages that exist only in Blob. Claude never passes either without the owner's OK. The container
comes from config/targets/<target>.yaml; the app and resource group from WIKI_PUSH_APP and
WIKI_PUSH_RESOURCE_GROUP (environment or .env) or --app/--resource-group. Sign in with `az login`.
"""
from __future__ import annotations

import argparse
import difflib
import os
import sys
from pathlib import Path

from azure.core.exceptions import AzureError
from dotenv import dotenv_values

import _wiki_app
import _wiki_sync
from _common import ScriptError, first_line, print_json, visible
from _wiki_local import LocalWiki, one_line, read_local, reveal

DEFAULT_TARGET = "luismonbo-com"


def _interactive() -> bool:
    try:
        return sys.stdin.isatty()
    except (AttributeError, ValueError):
        return False


def _read_wiki(folder: str) -> LocalWiki:
    root = Path(folder)
    if not root.is_dir():
        raise ScriptError(f"no wiki folder at {visible(folder)} (run from the repo root, or pass --dir)")
    return read_local(root)


def _print_problems(local: LocalWiki) -> None:
    for problem in local.problems:
        print(f"  {problem}")


def _setting(flag: str | None, name: str) -> str | None:
    if flag:
        return flag
    if os.environ.get(name):
        return os.environ[name]
    env_file = Path(".env")
    return dotenv_values(env_file).get(name) if env_file.is_file() else None


def _print_text_diff(path: str, old: bytes, new: bytes) -> None:
    before = old.decode("utf-8", errors="replace").splitlines()
    after = new.decode("utf-8", errors="replace").splitlines()
    for line in difflib.unified_diff(before, after, f"blob/{path}", f"wiki/{path}", lineterm=""):
        print(reveal(line))


def _print_plan(
    target: _wiki_sync.BlobTarget,
    plan: _wiki_sync.Plan,
    local: LocalWiki,
    remote: _wiki_sync.Remote,
    delete: bool,
    full: bool,
) -> None:
    where = f"{target.account_url.rstrip('/')}/{target.container}/{target.prefix}"
    print(f"wiki/ ({len(local.pages)} pages) -> {visible(where)}")
    for path in plan.new:
        print(f"  new           {path}")
    for path in plan.changed:
        print(f"  changed       {path}")
    for path in plan.remote_only:
        print(f"  {'delete' if delete else 'only in Blob':<13} {path}" + ("" if delete else "  (kept; --delete removes it)"))
    for name in plan.strange:
        print(f"  not a page    {one_line(name)}  (in Blob, never touched)")
    print(
        f"{len(plan.new)} new, {len(plan.changed)} changed, {len(plan.unchanged)} unchanged, "
        f"{len(plan.remote_only)} only in Blob"
    )
    if full:
        for path in plan.new:
            _print_text_diff(path, b"", local.pages[path])
        for path in plan.changed:
            _print_text_diff(path, remote.pages[path].data, local.pages[path])


def cmd_check(args: argparse.Namespace) -> None:
    local = _read_wiki(args.dir)
    if args.json:
        print_json({"pages": len(local.pages), "problems": local.problems})
    else:
        print(f"{len(local.pages)} pages in {visible(args.dir)}, {len(local.problems)} problem(s)")
        _print_problems(local)
    if local.problems:
        raise ScriptError(f"{len(local.problems)} problem(s) to fix")


def cmd_diff(args: argparse.Namespace) -> None:
    local = _read_wiki(args.dir)
    target = _wiki_sync.blob_target(args.target)
    with _wiki_sync.open_blob_store(target) as store:
        remote = _wiki_sync.read_remote(store, target)
    plan = _wiki_sync.make_plan(local.pages, remote)
    live = _wiki_sync.live_problems(remote, plan, delete=False)
    if args.json:
        print_json(
            {
                "problems": local.problems,
                "live_problems": live,
                "new": plan.new,
                "changed": plan.changed,
                "unchanged": len(plan.unchanged),
                "remote_only": plan.remote_only,
                "strange": plan.strange,
            }
        )
    else:
        _print_problems(local)
        _print_plan(target, plan, local, remote, delete=False, full=args.full)
        for problem in live:
            print(f"  {problem}")
    if local.problems or live:
        raise ScriptError(f"{len(local.problems) + len(live)} problem(s) to fix before a push")


def _confirm(args: argparse.Namespace, question: str) -> None:
    if args.yes:
        return
    if not _interactive():
        raise ScriptError("nothing published: no terminal to confirm on; pass --yes")
    try:
        answer = input(question)
    except EOFError:
        answer = ""
    if answer.strip().lower() != "y":
        raise ScriptError("nothing published")


def _restart_and_verify(ref: _wiki_app.AppRef, expected: int) -> None:
    az = _wiki_app.run_az
    revision = _wiki_app.active_revision(az, ref)
    before = _wiki_app.replica_names(az, ref, revision)
    if before:
        _wiki_app.restart(az, ref, revision)
        print(f"Restarted {revision}; waiting for a new replica...")
    else:
        _wiki_app.wake(az, ref, _wiki_app.fetch_url)
        print(f"{revision} was asleep; woke it, waiting for its replica...")
    replica = _wiki_app.wait_for_new_replica(az, ref, revision, before)
    line, count = _wiki_app.wiki_loaded_line(az, ref, revision, replica)
    print(line)
    if count != expected:
        raise ScriptError(f"{replica} loaded {count} pages, but Blob has {expected}")
    print(f"Done: {replica} loaded {count} pages.")


def cmd_push(args: argparse.Namespace) -> None:
    local = _read_wiki(args.dir)
    if local.problems:
        _print_problems(local)
        raise ScriptError(f"{len(local.problems)} problem(s) to fix; nothing was published")
    target = _wiki_sync.blob_target(args.target)
    ref = None
    if not args.no_restart:
        ref = _wiki_app.app_ref(
            _setting(args.app, "WIKI_PUSH_APP"),
            _setting(args.resource_group, "WIKI_PUSH_RESOURCE_GROUP"),
        )
    with _wiki_sync.open_blob_store(target) as store:
        remote = _wiki_sync.read_remote(store, target)
        plan = _wiki_sync.make_plan(local.pages, remote)
        _print_plan(target, plan, local, remote, delete=args.delete, full=args.full)
        live = _wiki_sync.live_problems(remote, plan, args.delete)
        if live:
            for problem in live:
                print(f"  {problem}")
            raise ScriptError(f"{len(live)} problem(s) in Blob; nothing was published")
        deletions = plan.remote_only if args.delete else []
        if not plan.new and not plan.changed and not deletions:
            print("Blob already matches wiki/: nothing to publish.")
            return
        then = f", then restart {ref.app}" if ref else ""
        removing = f" and delete {len(deletions)}" if deletions else ""
        _confirm(args, f"Upload {len(plan.new) + len(plan.changed)} page(s){removing}{then}? [y/N] ")
        _wiki_sync.apply_plan(
            store, target, plan, local.pages, remote, args.delete, lambda message: print(f"  {message}")
        )
        remote_after = _wiki_sync.read_remote(store, target)
    problems = _wiki_sync.mirror_problems(remote_after, local.pages, deleted=args.delete)
    if problems:
        raise ScriptError("Blob doesn't match wiki/ after the upload: " + "; ".join(problems))
    kept = [] if args.delete else plan.remote_only
    if kept:
        print(f"Blob has wiki/'s pages; {len(kept)} page(s) only in Blob stay live: {', '.join(kept)}")
    else:
        print("Blob matches wiki/.")
    if ref is None:
        print("Not restarting (--no-restart): the app keeps the wiki it loaded at startup.")
        return
    _restart_and_verify(ref, remote_after.markdown_count)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="wiki.py", description=__doc__.split("\n\n")[0])
    commands = parser.add_subparsers(dest="command", required=True, metavar="COMMAND")
    folder = argparse.ArgumentParser(add_help=False)
    folder.add_argument("--dir", default="wiki", help="the local wiki folder (default: wiki)")
    target = argparse.ArgumentParser(add_help=False)
    target.add_argument("--target", default=DEFAULT_TARGET, help=f"config/targets/<name>.yaml (default: {DEFAULT_TARGET})")

    check = commands.add_parser("check", parents=[folder], help="check the local pages")
    check.add_argument("--json", action="store_true")
    diff = commands.add_parser("diff", parents=[folder, target], help="compare with the Blob container")
    diff.add_argument("--json", action="store_true")
    diff.add_argument("--full", action="store_true", help="show the text of new and changed pages")
    push = commands.add_parser("push", parents=[folder, target], help="upload, restart and verify")
    push.add_argument("--full", action="store_true", help="show the text of new and changed pages before asking")
    push.add_argument("--delete", action="store_true", help="also delete pages that exist only in Blob")
    push.add_argument("--no-restart", action="store_true", help="upload only")
    push.add_argument("--yes", action="store_true", help="don't ask (Claude: only with the owner's OK)")
    push.add_argument("--app", help="the Container App (default: WIKI_PUSH_APP)")
    push.add_argument("--resource-group", help="its resource group (default: WIKI_PUSH_RESOURCE_GROUP)")
    return parser


_COMMANDS = {"check": cmd_check, "diff": cmd_diff, "push": cmd_push}


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    try:
        _COMMANDS[args.command](args)
    except ScriptError as exc:
        print(f"wiki.py: {one_line(str(exc))}", file=sys.stderr)
        return 1
    except AzureError as exc:
        print(f"wiki.py: Azure Storage: {one_line(first_line(exc))}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
