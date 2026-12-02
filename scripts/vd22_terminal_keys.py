"""Single-key commands on the foreground POSIX terminal; keep Ctrl+C working."""
import os
import select
import sys
import termios
import tty


class TerminalKeys:
    def __init__(self, fd=None):
        self.fd = sys.stdin.fileno() if fd is None else fd
        if not os.isatty(self.fd) or os.tcgetpgrp(self.fd) != os.getpgrp():
            raise RuntimeError('--manual needs an interactive foreground terminal')
        self.saved = termios.tcgetattr(self.fd)
        tty.setcbreak(self.fd)
        self.expected = None

    def arm(self, key, prompt=''):
        if self.expected != key:
            termios.tcflush(self.fd, termios.TCIFLUSH)
            self.expected = key
            if prompt:
                print(prompt, flush=True)

    def take(self, key):
        if self.expected != key or not select.select([self.fd], [], [], 0)[0]:
            return False
        data = os.read(self.fd, 1024)
        if not data:
            raise RuntimeError('manual terminal disconnected')
        if key.encode() not in data.upper():
            return False
        self.expected = None
        return True

    def close(self):
        termios.tcsetattr(self.fd, termios.TCSAFLUSH, self.saved)
