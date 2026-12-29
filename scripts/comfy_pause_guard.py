#!/usr/bin/env python3
"""
comfy_pause_guard.py — 24GB 显存边训边用 ComfyUI 实时算力让路守护器（零外部依赖）

核心机制：
1. 直连 ComfyUI WebSocket (ws://127.0.0.1:8188/ws)，毫秒级 (<20ms) 感知点击 Queue Prompt：
   - 收到 execution_start / status(queue_remaining > 0) -> 瞬间向训练进程组发 SIGSTOP；
   - 收到 status(queue_remaining == 0) -> 释放 ComfyUI 碎片 CUDA 缓存 (free_memory=True, 不卸载模型)
     并立即发 SIGCONT 无缝恢复训练（默认 0s 零延迟）。
2. 若 ComfyUI 尚未启动或重启，自动重连；退出或 Ctrl+C 时强制 SIGCONT，绝不把训练进程留在暂停态。
3. 支持手动强制暂停文件：touch /root/autodl-tmp/.locks/force_pause（rm 恢复）。
"""
import argparse
import base64
import json
import logging
import os
import signal
import socket
import struct
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Optional, Tuple

logging.basicConfig(
    level=logging.INFO,
    format="[%(asctime)s.%(msecs)03d] [GUARD] %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("comfy_guard")


class MinimalWSClient:
    """纯标准库 RFC 6455 本地 WebSocket 客户端（零 pip 依赖，毫秒级推送）"""

    def __init__(self, host: str, port: int, path: str, timeout: float = 1.0):
        self.host = host
        self.port = port
        self.path = path
        self.timeout = timeout
        self.sock: Optional[socket.socket] = None

    def connect(self) -> None:
        self.close()
        s = socket.create_connection((self.host, self.port), timeout=2.0)
        key = base64.b64encode(os.urandom(16)).decode("ascii")
        req = (
            f"GET {self.path} HTTP/1.1\r\n"
            f"Host: {self.host}:{self.port}\r\n"
            f"Upgrade: websocket\r\n"
            f"Connection: Upgrade\r\n"
            f"Sec-WebSocket-Key: {key}\r\n"
            f"Sec-WebSocket-Version: 13\r\n\r\n"
        )
        s.sendall(req.encode("ascii"))
        resp = b""
        while b"\r\n\r\n" not in resp:
            chunk = s.recv(4096)
            if not chunk:
                s.close()
                raise ConnectionError("WebSocket handshake closed")
            resp += chunk
        if b" 101 " not in resp.split(b"\r\n", 1)[0]:
            s.close()
            raise ConnectionError(f"WebSocket upgrade rejected: {resp[:120]!r}")
        s.settimeout(self.timeout)
        self.sock = s

    def _recv_exact(self, n: int) -> bytes:
        assert self.sock is not None
        buf = bytearray()
        while len(buf) < n:
            chunk = self.sock.recv(n - len(buf))
            if not chunk:
                raise ConnectionError("WebSocket EOF")
            buf.extend(chunk)
        return bytes(buf)

    def _send_pong(self, payload: bytes) -> None:
        assert self.sock is not None
        mask_key = os.urandom(4)
        length = len(payload)
        header = bytearray([0x8A])  # FIN + Pong
        if length < 126:
            header.append(0x80 | length)
        elif length < 65536:
            header.append(0x80 | 126)
            header.extend(struct.pack("!H", length))
        else:
            header.append(0x80 | 127)
            header.extend(struct.pack("!Q", length))
        header.extend(mask_key)
        masked = bytes(b ^ mask_key[i % 4] for i, b in enumerate(payload))
        self.sock.sendall(bytes(header) + masked)

    def recv_text(self) -> Optional[str]:
        """返回文本帧内容；超时返回 None；连接断开抛 ConnectionError"""
        assert self.sock is not None
        try:
            hdr = self._recv_exact(2)
        except socket.timeout:
            return None
        b1, b2 = hdr[0], hdr[1]
        opcode = b1 & 0x0F
        masked = bool(b2 & 0x80)
        length = b2 & 0x7F
        if length == 126:
            length = struct.unpack("!H", self._recv_exact(2))[0]
        elif length == 127:
            length = struct.unpack("!Q", self._recv_exact(8))[0]
        mask_key = self._recv_exact(4) if masked else b""
        payload = self._recv_exact(length) if length > 0 else b""
        if masked:
            payload = bytes(b ^ mask_key[i % 4] for i, b in enumerate(payload))
        if opcode == 0x8:  # Close
            raise ConnectionError("WebSocket closed by server")
        if opcode == 0x9:  # Ping
            self._send_pong(payload)
            return None
        if opcode == 0x1:  # Text
            return payload.decode("utf-8", errors="replace")
        return None  # Binary / Pong / Continuation ignored

    def close(self) -> None:
        if self.sock is not None:
            try:
                self.sock.close()
            except Exception:
                pass
            self.sock = None


def http_get_queue_count(host: str, port: int) -> Optional[int]:
    url = f"http://{host}:{port}/queue"
    try:
        with urllib.request.urlopen(url, timeout=0.5) as r:
            data = json.loads(r.read().decode("utf-8"))
            return len(data.get("queue_running", [])) + len(data.get("queue_pending", []))
    except Exception:
        return None


def http_free_vram_cache(host: str, port: int) -> None:
    """仅清空 PyTorch CUDA 碎片缓存，不卸载 ComfyUI 模型，延迟 ~10ms"""
    url = f"http://{host}:{port}/free"
    body = json.dumps({"unload_models": False, "free_memory": True}).encode("utf-8")
    req = urllib.request.Request(
        url, data=body, headers={"Content-Type": "application/json"}, method="POST"
    )
    try:
        with urllib.request.urlopen(req, timeout=0.5):
            pass
    except Exception:
        pass


def read_target_pgid(pgid_file: Path) -> Optional[int]:
    if not pgid_file.is_file():
        return None
    try:
        pgid = int(pgid_file.read_text(encoding="utf-8").strip())
        os.killpg(pgid, 0)  # 检查进程组是否仍存活
        return pgid
    except Exception:
        return None


class PauseController:
    def __init__(self, pgid_file: Path, host: str, port: int, free_on_idle: bool):
        self.pgid_file = pgid_file
        self.host = host
        self.port = port
        self.free_on_idle = free_on_idle
        self.paused = False
        self.last_pgid: Optional[int] = None

    def pause(self, reason: str) -> None:
        pgid = read_target_pgid(self.pgid_file)
        if pgid is None:
            return
        self.last_pgid = pgid
        if not self.paused:
            try:
                os.killpg(pgid, signal.SIGSTOP)
                self.paused = True
                logger.info("⏸  已秒停训练 (pgid=%d) | 原因: %s", pgid, reason)
            except ProcessLookupError:
                self.paused = False

    def resume(self, reason: str) -> None:
        pgid = read_target_pgid(self.pgid_file) or self.last_pgid
        if self.paused and pgid is not None:
            if self.free_on_idle:
                http_free_vram_cache(self.host, self.port)
            try:
                os.killpg(pgid, signal.SIGCONT)
                logger.info("▶  已恢复训练 (pgid=%d) | 原因: %s", pgid, reason)
            except ProcessLookupError:
                pass
            self.paused = False


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="ComfyUI 实时暂停/恢复训练守护器")
    p.add_argument("--pgid-file", type=str, default="/root/autodl-tmp/.locks/train.pgid")
    p.add_argument("--force-pause-file", type=str, default="/root/autodl-tmp/.locks/force_pause")
    p.add_argument("--host", type=str, default="127.0.0.1")
    p.add_argument("--port", type=int, default=8188)
    p.add_argument("--resume-delay", type=float, default=0.0, help="ComfyUI 出图完成后多久恢复训练（秒，默认 0s 立即恢复）")
    p.add_argument("--no-free-on-idle", action="store_true", help="恢复训练前不调用 ComfyUI /free 释放碎片显存")
    p.add_argument("--exit-when-train-done", action="store_true", help="训练进程组退出后自动结束守护器")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    pgid_file = Path(args.pgid_file)
    force_file = Path(args.force_pause_file)
    ctrl = PauseController(pgid_file, args.host, args.port, free_on_idle=not args.no_free_on_idle)

    stop_requested = False

    def handle_sig(_signum, _frame):
        nonlocal stop_requested
        stop_requested = True

    signal.signal(signal.SIGINT, handle_sig)
    signal.signal(signal.SIGTERM, handle_sig)

    ws = MinimalWSClient(args.host, args.port, "/ws?clientId=autodl_wf_guard", timeout=0.25)
    connected = False
    comfy_busy = False
    idle_since: Optional[float] = None
    seen_train = False

    logger.info(
        "守护器已启动 | ComfyUI=%s:%d | resume_delay=%.2fs | pgid_file=%s",
        args.host, args.port, args.resume_delay, pgid_file,
    )

    try:
        while not stop_requested:
            # 检查训练是否还在运行
            cur_pgid = read_target_pgid(pgid_file)
            if cur_pgid is not None:
                seen_train = True
            elif args.exit_when_train_done and seen_train:
                logger.info("检测到训练进程组已结束，守护器自动退出。")
                break

            # 手动强制暂停文件优先级最高
            if force_file.exists():
                ctrl.pause(f"手动暂停文件存在 ({force_file})")
                idle_since = None
                time.sleep(0.2)
                continue

            # 建立/维护 WebSocket 长连接
            if not connected:
                try:
                    ws.connect()
                    connected = True
                    logger.info("已连接 ComfyUI WebSocket（实时推送已激活）")
                    q = http_get_queue_count(args.host, args.port)
                    comfy_busy = bool(q and q > 0)
                    if comfy_busy:
                        ctrl.pause(f"ComfyUI 当前有 {q} 个活跃任务")
                        idle_since = None
                except Exception:
                    # ComfyUI 尚未启动：保持训练正常运行，低频重试连接
                    if ctrl.paused:
                        ctrl.resume("ComfyUI 未运行")
                    time.sleep(0.5)
                    continue

            # 读取 WebSocket 实时事件（超时 0.25s，不阻塞恢复计时）
            try:
                msg_text = ws.recv_text()
            except ConnectionError:
                connected = False
                ws.close()
                logger.info("ComfyUI WebSocket 断开，等待重连...")
                comfy_busy = False
                idle_since = time.monotonic()
                continue

            if msg_text:
                try:
                    evt = json.loads(msg_text)
                    etype = evt.get("type", "")
                    edata = evt.get("data", {}) or {}
                    if etype == "execution_start":
                        comfy_busy = True
                        idle_since = None
                        ctrl.pause("ComfyUI execution_start")
                    elif etype == "status":
                        rem = (
                            edata.get("status", {})
                            .get("exec_info", {})
                            .get("queue_remaining", 0)
                        )
                        if rem > 0:
                            comfy_busy = True
                            idle_since = None
                            ctrl.pause(f"ComfyUI queue_remaining={rem}")
                        else:
                            comfy_busy = False
                            if idle_since is None:
                                idle_since = time.monotonic()
                    elif etype == "executing" and edata.get("node") is None:
                        # 节点执行结束，立刻复核队列是否已空
                        q = http_get_queue_count(args.host, args.port)
                        if q == 0:
                            comfy_busy = False
                            if idle_since is None:
                                idle_since = time.monotonic()
                except Exception:
                    pass

            # 空闲达到 resume_delay（默认 0.5s）即秒恢复训练
            if not comfy_busy and ctrl.paused:
                if idle_since is None:
                    idle_since = time.monotonic()
                if (time.monotonic() - idle_since) >= args.resume_delay:
                    ctrl.resume("ComfyUI 队列已清空")
                    idle_since = None
    finally:
        ws.close()
        ctrl.resume("守护器退出，强制恢复训练")


if __name__ == "__main__":
    main()
