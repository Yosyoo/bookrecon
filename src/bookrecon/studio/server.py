"""Loopback-only workbench. Run the existing CLI in an isolated child process."""

import io
import json
import os
import re
import shutil
import subprocess
import sys
import threading
from datetime import datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, unquote, urlsplit
from uuid import uuid4

import pypdfium2 as pdfium

from ..quality import assess_report, delivery_verdict
from ..util import file_hash, parse_pages
from .settings import CONFIG, ModelSettings, original_config, settings_info

BOOKS = Path("data/books")
RUNS = Path("results/runs/studio")
STATIC = Path(__file__).parent
FILES = {
    "book.pdf": "重建 PDF",
    "quality.json": "质量报告",
    "book.typ": "Typst 源文件",
    "discovery.json": "页型聚类发现",
    "book_design.json": "多页型设计规范",
    "template_assignments.json": "模板匹配记录",
    "verification.json": "多尺度验证与归因",
    "whole_book_contact.png": "代表页",
    "whole_book_hf.png": "页眉页脚",
    "whole_book_details.png": "局部细节",
    "whole_book_census.json": "普查数据",
}
TYPES = {
    "jpg": "image/jpeg",
    "html": "text/html; charset=utf-8",
    "css": "text/css",
    "js": "text/javascript",
    "pdf": "application/pdf",
    "typ": "text/plain; charset=utf-8",
    "png": "image/png",
    "json": "application/json",
}
pdf_lock = threading.Lock()  # PDFium is not thread safe, even across documents.


def document(path, number=None):
    with pdf_lock, pdfium.PdfDocument(path) as pdf:
        if number is None:
            if not len(pdf):
                raise ValueError("PDF 没有可读页面")
            return len(pdf)
        if not 1 <= number <= len(pdf):
            raise ValueError("页码超出范围")
        page = pdf[number - 1]
        buf = io.BytesIO()
        page.render(scale=2000 / max(page.get_size())).to_pil().save(buf, "JPEG", quality=91)
        return buf.getvalue()


def library():
    items = []
    for path in sorted(BOOKS.iterdir(), reverse=True):
        if path.suffix.lower() != ".pdf" or path.is_symlink() or not path.is_file():
            continue
        try:
            items.append({"name": path.name, "pages": document(path), "size": path.stat().st_size})
        except (pdfium.PdfiumError, ValueError, OSError):
            continue
    return items


def import_pdf(stream, size, name):
    if not 0 < size <= 1024**3 or Path(name).name != name or not name.lower().endswith(".pdf"):
        raise ValueError("请选择 1 GB 以内的 PDF")
    path = BOOKS / name
    temp = BOOKS / (uuid4().hex + ".part")
    try:
        with temp.open("xb") as file:
            while size:
                chunk = stream.read(min(size, 1024**2))
                if not chunk:
                    raise ValueError("文件传输中断")
                file.write(chunk)
                size -= len(chunk)
        document(temp)
        try:
            if os.name == "nt":
                os.rename(temp, path)
            else:
                os.link(temp, path)
        except FileExistsError:
            raise ValueError("已有同名文件，请从书库选择或重命名后导入") from None
    finally:
        temp.unlink(missing_ok=True)


def command(data, output, ready):
    name, mode = data["name"], data["mode"]
    book = next((b for b in library() if b["name"] == name), None)
    if not book:
        raise ValueError("请重新选择书籍")
    if mode not in ("census", "hierarchy"):
        raise ValueError("未知运行模式")
    args = [
        sys.executable,
        "-m",
        "bookrecon.cli",
        "census" if mode == "census" else "run",
        str(BOOKS / name),
        "--output",
        str(output),
    ]
    if mode == "census":
        return args
    first, last = int(data["first"]), int(data["last"])
    dpi, rounds = int(data["dpi"]), int(data["rounds"])
    if not 1 <= first <= last <= book["pages"]:
        raise ValueError("请检查起止页码")
    if dpi not in (144, 200, 300) or not 2 <= rounds <= 5:
        raise ValueError("请检查分辨率与反馈轮数")
    if not ready:
        raise ValueError("请在模型设置中配置多模态 API")
    args += [
        "--pages", f"{first}-{last}",
        "--dpi", str(dpi),
        "--config", str(CONFIG),
        "--rounds", str(rounds),
        "--spec-cache", str(RUNS.parent / "studio-themes"),
    ]
    return args


def stage(folder):
    for file, label in [
        ("book.program.json", "排版与合订"),
        ("degradation.json", "识别页面内容"),
        ("spec.json", "分析字体与版式"),
        ("measure.json", "反演出版规格"),
    ]:
        if (folder / file).exists():
            return label
    return "扫描与测量"


FINISHED = {"done", "diagnostic", "review"}


def classify(job, folder):
    if job["state"] not in FINISHED or job.get("mode") == "census":
        return
    if job.get("mode") != "hierarchy":
        job["state"] = "diagnostic"
        return
    try:
        report = json.loads((folder / "hierarchy_typst" / "hierarchy_report.json").read_text())
        quality = assess_report(report)
        if quality["state"] == "done":
            summary = json.loads((folder / "summary.json").read_text())
            published = summary["deliverables"]
            if (
                job["state"] != "done"
                or summary.get("status") != "accepted"
                or summary["vision_probe"].get("vision_verified") is not True
                or not published.get("book_pdf")
                or published.get("book_pdf_sha256") != file_hash(folder / "book.pdf")
            ):
                raise ValueError("No verified delivery")
            quality = delivery_verdict(
                report,
                json.loads((folder / "verification.json").read_text()),
                parse_pages(job["pages"]),
                document(folder / "book.pdf"),
            )
    except (OSError, TypeError, ValueError, KeyError, AttributeError, pdfium.PdfiumError):
        quality = assess_report({})
    job.update(quality=quality, state=quality["state"])


def result_files(job, folder):
    if job["state"] not in FINISHED:
        return {}
    published = (
        job.get("mode") == "hierarchy"
        and job["state"] == "done"
        and job.get("quality", {}).get("accepted") is True
    )
    files = {
        name: label
        for name, label in FILES.items()
        if (published or name not in ("book.pdf", "book.typ"))
        and (folder / name).is_file() and not (folder / name).is_symlink()
    }
    if job.get("mode") == "hierarchy":
        for panel in sorted((folder / "hierarchy_typst").glob("compare-p*.png")):
            match = re.fullmatch(r"compare-p([0-9]{4,})(?:-spill([0-9]{2,}))?\.png", panel.name)
            if match and panel.is_file() and not panel.is_symlink():
                suffix = f" · 续页 {int(match[2])}" if match[2] else ""
                files[panel.name] = f"第 {int(match[1])} 页对照{suffix}"
    return files


class Jobs:
    def __init__(self):
        self.lock = threading.Lock()
        self.process = None
        self.records = {}
        for path in sorted(RUNS.glob("*/job.json"), reverse=True):
            job = json.loads(path.read_text())
            if job["state"] == "running":
                job["state"] = "interrupted"
            classify(job, path.parent)
            self.records[path.parent.name] = job

    def snapshot(self):
        with self.lock:
            return [
                dict(
                    job,
                    stage=stage(RUNS / key),
                    files=result_files(job, RUNS / key),
                )
                for key, job in self.records.items()
            ]

    def save(self, job):
        folder = RUNS / job["id"]
        temp = folder / "job.tmp"
        temp.write_text(json.dumps(job, ensure_ascii=False))
        temp.replace(folder / "job.json")

    def start(self, data, settings):
        with self.lock:
            if self.process:
                raise ValueError("已有任务正在运行")
            key = datetime.now().strftime("%Y%m%d-%H%M%S-") + uuid4().hex[:6]
            folder = RUNS / key
            args = command(data, folder, settings.ready)
            env = os.environ.copy()
            if data["mode"] != "hierarchy":
                for var in (
                    "BOOKRECON_VLM_API_KEY",
                    "OPENAI_API_KEY",
                    original_config().vlm.api_key_env,
                ):
                    env.pop(var, None)
                env["BOOKRECON_ENV_FILE"] = ""
            folder.mkdir(parents=True)
            if data["mode"] == "hierarchy":
                config_path = settings.prepare_job(folder, env)
                args[args.index("--config") + 1] = str(config_path)
            job = {
                "id": key,
                "name": data["name"],
                "mode": data["mode"],
                "state": "running",
                "pages": "全书" if data["mode"] == "census" else args[args.index("--pages") + 1],
                "start": int(datetime.now().timestamp()),
            }
            self.save(job)
            self.process = subprocess.Popen(
                args,
                env=env,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.PIPE,
                text=True,
                errors="replace",
            )
            self.records = {key: job, **self.records}
            threading.Thread(target=self.watch, args=(self.process, job), daemon=True).start()
            return key

    def watch(self, process, job):
        # Report exception types only. Provider errors may contain credentials.
        error = ""
        for line in process.stderr:
            for kind in (
                "MemoryError",
                "RuntimeError",
                "ValueError",
                "FileNotFoundError",
                "ConnectionError",
                "TimeoutError",
                "ImportError",
                "HTTPStatusError",
            ):
                if kind in line:
                    error = kind
        code = process.wait()
        with self.lock:
            expected = "whole_book_census.json" if job["mode"] == "census" else "book.pdf"
            ok = code == 0 and (RUNS / job["id"] / expected).exists()
            job.update(
                state="cancelled" if code < 0 else "done" if ok else "failed",
                end=int(datetime.now().timestamp()),
                error=error or f"退出码 {code}",
            )
            if code == 2 and job["mode"] == "hierarchy" and (RUNS / job["id"] / "quality.json").is_file():
                job["state"] = "diagnostic"
            classify(job, RUNS / job["id"])
            self.process = None
            self.save(job)

    def stop(self, key):
        with self.lock:
            if self.process and self.records.get(key, {}).get("state") == "running":
                self.process.terminate()


class Handler(BaseHTTPRequestHandler):
    def reply(self, value, kind="json", status=200):
        if kind == "json" and not isinstance(value, Path):
            value = json.dumps(value).encode()
        self.send_response(status)
        self.send_header("Content-Type", TYPES[kind])
        self.send_header(
            "Content-Length", str(value.stat().st_size if isinstance(value, Path) else len(value))
        )
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Content-Security-Policy", "default-src 'self'; frame-ancestors 'none'")
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        if isinstance(value, Path):
            with value.open("rb") as file:
                shutil.copyfileobj(file, self.wfile)
        else:
            self.wfile.write(value)

    def handle_request(self):
        host = self.headers.get("Host")
        if (
            host != f"127.0.0.1:{self.server.server_port}"
            or (self.headers.get("Origin", f"http://{host}") != f"http://{host}")
            or self.headers.get("Sec-Fetch-Site") == "cross-site"
        ):
            return self.send_error(403)
        url = urlsplit(self.path)
        query = parse_qs(url.query)
        jobs = self.server.jobs
        if self.command == "POST":
            if self.headers.get("X-BookRecon") != "1":
                return self.send_error(403)
            size = int(self.headers["Content-Length"])
            if url.path == "/import":
                import_pdf(self.rfile, size, query["name"][0])
                return self.reply(library())
            if not 0 < size <= 4096:
                return self.send_error(400)
            data = json.loads(self.rfile.read(size))
            if url.path == "/run":
                settings = self.server.settings
                if data["mode"] == "hierarchy" and data.get("base_url") != settings.base_url:
                    raise ValueError("模型地址已更新，请打开模型设置确认后重试")
                return self.reply(jobs.start(data, settings))
            if url.path == "/model-settings":
                with self.server.settings_lock:
                    settings = self.server.settings.update(data)
                    if data.get("persist", True):
                        settings = settings.save()
                    self.server.settings = settings
                return self.reply(settings.public())
            if url.path == "/model-settings/test":
                return self.reply(self.server.settings.update(data).check_connection())
            if url.path == "/stop":
                jobs.stop(data["id"])
                return self.reply(True)
        elif url.path in ("/", "/app.js", "/style.css"):
            path = STATIC / (url.path[1:] or "index.html")
            return self.reply(path, path.suffix[1:])
        elif url.path == "/library":
            return self.reply({"books": library(), "model": self.server.settings.public()})
        elif url.path == "/model-settings":
            return self.reply(settings_info(self.server.settings))
        elif url.path == "/jobs":
            return self.reply(jobs.snapshot())
        elif url.path == "/preview":
            name = query["name"][0]
            path = BOOKS / name
            if Path(name).name == name and path.suffix.lower() == ".pdf" and not path.is_symlink():
                return self.reply(document(path, int(query["page"][0])), "jpg")
        elif url.path.startswith("/files/"):
            _, _, key, file = unquote(url.path).split("/")
            folder = RUNS / key
            if key in jobs.records and file in result_files(jobs.records[key], folder):
                path = folder / file if file in FILES else folder / "hierarchy_typst" / file
                if path.resolve().is_relative_to(folder.resolve()) and path.is_file():
                    return self.reply(path, path.suffix[1:])
        self.send_error(404)

    def do_GET(self):
        try:
            self.handle_request()
        except (BrokenPipeError, ConnectionResetError):
            pass
        except (ValueError, TypeError, KeyError, OSError, pdfium.PdfiumError) as exc:
            msg = str(exc) if type(exc) is ValueError else "无法处理文件，请检查 PDF 和运行参数"
            self.reply({"error": msg}, status=400)

    do_POST = do_GET

    def log_message(self, *args):
        pass


def serve(port):
    BOOKS.mkdir(parents=True, exist_ok=True)
    with ThreadingHTTPServer(("127.0.0.1", port), Handler) as server:
        server.jobs = Jobs()
        server.settings = ModelSettings.from_environment()
        server.settings_lock = threading.Lock()
        print(f"BookRecon  http://127.0.0.1:{server.server_port}   Ctrl+C 停止服务", flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            if server.jobs.process:
                server.jobs.stop(next(iter(server.jobs.records)))
