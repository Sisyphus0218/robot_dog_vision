"""Linux 终端按键：只提交蹲下退出请求，不调用 SDK。"""

import os
import select
import sys
import threading

if os.name == "posix":
    import termios
    import tty


class TerminalExitKeys:
    def __init__(self, on_exit, stream=None):
        self.on_exit = on_exit
        self.stream = sys.stdin if stream is None else stream
        self._fd = None
        self._settings = None
        self._stop = threading.Event()
        self._thread = None

    def __enter__(self):
        if os.name != "posix":
            print("Terminal keys unavailable on this platform; use display keys or Ctrl+C", flush=True)
            return self
        try:
            fd = self.stream.fileno()
            if not os.isatty(fd):
                raise ValueError("stdin is not a terminal")
        except (AttributeError, OSError, ValueError):
            print("Terminal keys unavailable (no TTY); use display keys or Ctrl+C", flush=True)
            return self
        self._fd = fd
        self._settings = termios.tcgetattr(fd)
        try:
            tty.setcbreak(fd)
            self._thread = threading.Thread(target=self._read, name="pose-exit-keys", daemon=True)
            self._thread.start()
        except BaseException:
            termios.tcsetattr(fd, termios.TCSADRAIN, self._settings)
            raise
        print("按 2 或 q 蹲下后退出（无需回车）；Ctrl+C 仅清零退出", flush=True)
        return self

    def _read(self):
        escape = False
        while not self._stop.is_set():
            try:
                ready, _, _ = select.select([self._fd], [], [], 0.1)
                if not ready:
                    escape = False
                    continue
                data = os.read(self._fd, 32)
            except OSError:
                return
            if not data:
                return
            for key in data.decode("utf-8", errors="ignore"):
                # Ignore arrow/function-key sequences, including embedded digits.
                if key == "\x1b":
                    escape = True
                elif escape:
                    if key.isalpha() or key == "~":
                        escape = False
                elif key in ("2", "q", "Q"):
                    self.on_exit()
                    return

    def __exit__(self, *args):
        self._stop.set()
        try:
            if self._thread is not None:
                self._thread.join()
        finally:
            if self._settings is not None:
                termios.tcsetattr(self._fd, termios.TCSADRAIN, self._settings)
