"""Sync selected Mini Cheetah artifacts between rough_minich and publish."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import suppress
from datetime import datetime
import fcntl
import os
from pathlib import Path
import re
import shutil
import sys
import tempfile
import time


LOGS = Path(__file__).resolve().parents[2] / "logs"
POLICIES = Path("exported/policies")
CHECKPOINT_NAME = re.compile(r"model_(\d+)\.pt")
MODEL_SETTLE_SECONDS = 2
MODES = {"logs": "仅日志", "pt": "日志 + 最新 .pt", "onnx": "日志 + 最新 .pt + 配套 ONNX"}
MONTHS = ("Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec")
RUN_NAME = re.compile(r"([A-Za-z]{3})(\d{2})_(\d{2})-(\d{2})-(\d{2})_.+")


def roots(direction):
    training = LOGS / "rough_minich"
    publish = LOGS / "checkpoint/publish"
    return (publish, training) if direction == "import" else (training, publish)


def list_runs(source, month=None):
    if not source.is_dir():
        return []
    now = datetime.now()
    runs = []
    for path in source.iterdir():
        match = RUN_NAME.fullmatch(path.name)
        if not match or path.is_symlink() or not path.is_dir():
            continue
        with suppress(ValueError):
            run_month = MONTHS.index(match[1]) + 1
            if month is not None and run_month != month:
                continue
            fields = (run_month, *(int(value) for value in match.groups()[1:]))
            started = datetime(now.year, *fields)
            if started > now:
                started = datetime(now.year - 1, *fields)
            runs.append((started, path.name))
    return [name for _, name in sorted(runs, reverse=True)]


def select_files(run, mode):
    files = sorted(path for path in run.glob("events.out.tfevents.*") if path.is_file())
    reward_weights = run / "reward_weights.json"
    if reward_weights.is_file():
        files.append(reward_weights)
    pending = [] if files else ["等待训练日志"]
    if mode == "logs":
        return files, pending

    checkpoints = []
    for path in run.glob("model_*.pt"):
        match = CHECKPOINT_NAME.fullmatch(path.name)
        if match and path.is_file():
            checkpoints.append((int(match[1]), path))
    if not checkpoints:
        return files, pending + ["等待 .pt 检查点"]

    _, checkpoint = max(checkpoints)
    files.append(checkpoint)
    if mode == "onnx":
        onnx = run / POLICIES / (checkpoint.stem + ".onnx")
        if onnx.is_file():
            files.append(onnx)
        else:
            pending.append(f"等待配套 ONNX {onnx.name}")
    return files, pending


def file_status(source, destination):
    before = source.stat()
    with suppress(FileNotFoundError):
        current = destination.stat()
        if (before.st_size, before.st_mtime_ns) == (current.st_size, current.st_mtime_ns):
            return "当前一致"
    if source.suffix in (".pt", ".onnx"):
        if before.st_size == 0 or time.time() - before.st_mtime < MODEL_SETTLE_SECONDS:
            return "写入中"
    return "覆盖" if destination.exists() else "新增"


def copy_file(source, destination):
    before = source.stat()

    destination.parent.mkdir(parents=True, exist_ok=True)
    fd, name = tempfile.mkstemp(prefix=".sync-", dir=destination.parent)
    os.close(fd)
    temporary = Path(name)
    try:
        shutil.copy2(source, temporary)
        after = source.stat()
        if (before.st_ino, before.st_size, before.st_mtime_ns) != (
            after.st_ino, after.st_size, after.st_mtime_ns
        ):
            return f"文件正在更新，等待重试 {source.name}"
        temporary.replace(destination)
    finally:
        temporary.unlink(missing_ok=True)
    return None


def make_plan(run, destination, mode):
    files, pending = select_files(run, mode)
    plan = []
    for source in files:
        target = destination / source.relative_to(run)
        try:
            status = file_status(source, target)
        except FileNotFoundError:
            pending.append(f"文件已变动，等待重试 {source.name}")
        else:
            if status == "写入中":
                pending.append(f"等待文件写入完成 {source.name}")
            elif status != "当前一致":
                plan.append((source, target, status))
    return plan, pending


def describe(run, destination, plan, pending):
    lines = [f"来源  {run}", f"目标  {destination}", ""]
    lines.extend(f"{status}  {source.relative_to(run)}" for source, _, status in plan)
    if not plan:
        lines.append("当前没有需要复制的文件")
    lines.extend(pending)
    return "\n".join(lines)


def execute_plan(plan, pending):
    copied = 0
    for source, target, approved_status in plan:
        try:
            status = file_status(source, target)
            if status == "当前一致":
                continue
            if status != approved_status:
                pending.append(f"文件状态已变动，请重新预览 {source.name}")
                continue
            message = copy_file(source, target)
        except OSError as exc:
            message = f"复制失败 {source.name}，{exc}"
        if message:
            pending.append(message)
        else:
            copied += 1
            print(f"已同步 {target}", flush=True)
    return copied, pending


def show_window():
    import tkinter as tk
    from tkinter import messagebox, ttk

    try:
        window = tk.Tk()
    except tk.TclError as exc:
        raise RuntimeError(str(exc)) from exc
    window.title("Mini Cheetah 模型同步")
    window.minsize(640, 340)
    panel = ttk.Frame(window, padding=16)
    panel.pack(fill="both", expand=True)
    panel.columnconfigure(0, weight=1)
    panel.rowconfigure(4, weight=1)
    direction = tk.StringVar(value="import")
    run_name = tk.StringVar()
    december_only = tk.BooleanVar()
    status = tk.StringVar()
    worker = ThreadPoolExecutor(max_workers=1)

    def refresh():
        source, destination = roots(direction.get())
        names = list_runs(source, 12 if december_only.get() else None)
        run_box["values"] = names
        run_name.set(names[0] if names else "")
        if names:
            compare()
        else:
            qualifier = "12 月的" if december_only.get() else ""
            status.set(f"来源没有{qualifier}训练运行")
            display(f"来源  {source}\n目标  {destination}\n\n{status.get()}")

    def display(text):
        preview.configure(state="normal")
        preview.delete("1.0", "end")
        preview.insert("1.0", text)
        preview.configure(state="disabled")

    def compare(mode="onnx"):
        if not run_name.get():
            return None
        source, target = roots(direction.get())
        run, destination = source / run_name.get(), target / run_name.get()
        try:
            plan, pending = make_plan(run, destination, mode)
        except OSError as exc:
            messagebox.showerror("预览失败", str(exc), parent=window)
            return
        summary = describe(run, destination, plan, pending)
        display(summary)
        status.set(f"{run.name}，{len(plan)} 个文件可同步")
        return plan, pending, summary

    def start(mode):
        comparison = compare(mode)
        if comparison is None:
            return
        plan, pending, summary = comparison
        if not plan:
            status.set("没有可同步的文件")
            return
        if not messagebox.askokcancel("确认同步", summary, default="cancel", parent=window):
            status.set("已取消")
            return
        for button in buttons:
            button.state(["disabled"])
        status.set("正在同步…")
        future = worker.submit(execute_plan, plan, pending)

        def finish():
            if not future.done():
                window.after(100, finish)
                return
            for button in buttons:
                button.state(["!disabled"])
            copied, issues = future.result()
            status.set(f"已复制 {copied} 个文件" + (f"，{len(issues)} 项待处理" if issues else ""))
            if issues:
                display(summary + "\n\n" + "\n".join(issues))

        window.after(100, finish)

    chooser = ttk.Frame(panel)
    chooser.grid(row=0, column=0, sticky="w")
    ttk.Radiobutton(chooser, text="测试机：publish → rough_minich", variable=direction,
                    value="import", command=refresh).pack(side="left")
    ttk.Radiobutton(chooser, text="训练机：rough_minich → publish", variable=direction,
                    value="export", command=refresh).pack(side="left", padx=12)
    filters = ttk.Frame(panel)
    filters.grid(row=1, column=0, sticky="w", pady=(12, 0))
    ttk.Label(filters, text="训练运行（自动选最新）").pack(side="left")
    ttk.Checkbutton(filters, text="只看 12 月", variable=december_only,
                    command=refresh).pack(side="left", padx=12)
    run_box = ttk.Combobox(panel, textvariable=run_name, state="readonly")
    run_box.grid(row=2, column=0, sticky="ew")
    run_box.bind("<<ComboboxSelected>>", lambda _: compare())
    actions = ttk.Frame(panel)
    actions.grid(row=3, column=0, sticky="w", pady=12)
    buttons = []
    for mode, label in MODES.items():
        button = ttk.Button(actions, text=label, command=lambda choice=mode: start(choice))
        button.pack(side="left", padx=(0, 8))
        buttons.append(button)
    ttk.Button(actions, text="刷新目录", command=refresh).pack(side="left")
    preview = tk.Text(panel, height=10, wrap="word")
    preview.grid(row=4, column=0, sticky="nsew")
    ttk.Label(panel, textvariable=status).grid(row=5, column=0, sticky="w", pady=(8, 0))
    refresh()
    try:
        window.mainloop()
    finally:
        worker.shutdown()
    return 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", nargs="?", help="训练目录名，命令行省略时自动选来源中最新的运行")
    parser.add_argument("--month", type=int, choices=range(1, 13), metavar="月份",
                        help="自动查找时仅比较指定月份")
    parser.add_argument("--direction", choices=("import", "export"), default="import",
                        help="import 从 publish 导入（默认），export 从训练目录发布")
    parser.add_argument("--mode", choices=MODES,
                        help="logs 仅日志，pt 加最新检查点，onnx 再加配套 ONNX")
    parser.add_argument("--yes", action="store_true", help="预先确认命令行同步")
    parser.add_argument("--watch", action="store_true", help="持续同步，按 Ctrl+C 停止")
    parser.add_argument("--interval", type=int, default=10, help="扫描间隔，默认 10 秒")
    parser.add_argument("--dry-run", action="store_true", help="预览同步一次")
    args = parser.parse_args()
    if len(sys.argv) == 1:
        try:
            return show_window()
        except (ImportError, RuntimeError) as exc:
            parser.exit(1, f"无法打开图形窗口：{exc}\n")
    if not args.mode:
        parser.error("命令行同步需要 --mode")
    if args.run and args.month is not None:
        parser.error("--month 仅用于自动选择训练运行")
    if args.interval <= 0 or (args.watch and args.dry_run):
        parser.error("扫描间隔须为正数，且 --watch 和 --dry-run 不能同时使用")

    source_root, destination_root = roots(args.direction)
    name = args.run
    if name is None:
        names = list_runs(source_root, args.month)
        if not names:
            qualifier = f" {args.month} 月的" if args.month else ""
            parser.error(f"来源 {source_root} 中没有{qualifier}训练运行")
        name = names[0]
    run = source_root / name
    if name == ".." or Path(name).name != name or not run.is_dir() or run.is_symlink():
        parser.error(f"找不到训练目录 {run}")
    publish = LOGS / "checkpoint/publish"
    destination = destination_root / run.name
    approved = args.yes
    if not args.dry_run and not approved and not sys.stdin.isatty():
        parser.error("需要交互确认，或显式指定 --yes")

    fd = None
    try:
        # Lock the existing publish directory only while scanning and copying.
        if not args.dry_run:
            fd = os.open(publish, os.O_RDONLY | os.O_DIRECTORY)
        previous = None
        while True:
            if fd is not None:
                fcntl.flock(fd, fcntl.LOCK_EX)
            try:
                plan, pending = make_plan(run, destination, args.mode)
                if args.dry_run:
                    print(describe(run, destination, plan, pending))
                    return 0
                if not approved:
                    print(describe(run, destination, plan, pending))
                    prompt = "确认启动持续同步？[y/N] " if args.watch else "确认同步？[y/N] "
                    if (plan or args.watch) and input(prompt).strip().lower() != "y":
                        return 0
                    approved = True
                _, pending = execute_plan(plan, pending)
            finally:
                if fd is not None:
                    fcntl.flock(fd, fcntl.LOCK_UN)
            if pending != previous:
                for message in pending:
                    print(message, file=sys.stderr, flush=True)
            if not args.watch:
                return int(bool(pending))
            previous = pending
            time.sleep(args.interval)
    except (KeyboardInterrupt, EOFError):
        return 0
    except OSError as exc:
        print(f"同步失败 {exc}", file=sys.stderr)
        return 1
    finally:
        if fd is not None:
            os.close(fd)


if __name__ == "__main__":
    raise SystemExit(main())
