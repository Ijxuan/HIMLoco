"""Write size-limited TensorBoard event files for a single training run."""

import os
from pathlib import Path
import time

from tensorboard.compat.proto.event_pb2 import Event
from tensorboard.summary.writer.record_writer import RecordWriter
from torch.utils.tensorboard.summary import scalar


class RollingScalarWriter:
    # Leave headroom below GitHub's 100 MiB limit and the decimal 100 MB mark.
    MAX_FILE_BYTES = 95_000_000
    # TFRecord adds an 8-byte length and two 4-byte checksums to each event.
    RECORD_OVERHEAD = 16

    def __init__(self, log_dir, max_file_bytes=MAX_FILE_BYTES):
        self._log_dir = Path(log_dir)
        self._log_dir.mkdir(parents=True, exist_ok=True)
        seconds, nanoseconds = divmod(time.time_ns(), 1_000_000_000)
        # Sort after legacy SummaryWriter files created in the same second.
        self._filename_prefix = f"events.out.tfevents.{seconds:010d}.~{nanoseconds:09d}.{os.getpid()}"
        self._part = 0
        self._writer = None
        self._file_bytes = 0
        self._max_file_bytes = max_file_bytes
        self._header = Event(wall_time=time.time(), file_version="brain.Event:2").SerializeToString()
        self._header_bytes = len(self._header) + self.RECORD_OVERHEAD

    def add_scalar(self, tag, value, step, walltime=None):
        event = Event(
            wall_time=time.time() if walltime is None else walltime,
            step=int(step),
            summary=scalar(tag, value),
        ).SerializeToString()
        event_bytes = len(event) + self.RECORD_OVERHEAD
        if self._header_bytes + event_bytes > self._max_file_bytes:
            raise ValueError(f"TensorBoard event for {tag!r} exceeds the event file size limit")

        if self._writer is None or self._file_bytes + event_bytes > self._max_file_bytes:
            self.close()
            self._part += 1
            path = self._log_dir / f"{self._filename_prefix}.{self._part:08d}"
            self._writer = RecordWriter(path.open("xb"))
            self._writer.write(self._header)
            self._file_bytes = self._header_bytes

        self._writer.write(event)
        self._file_bytes += event_bytes

    def flush(self):
        if self._writer is not None:
            self._writer.flush()

    def close(self):
        if self._writer is not None:
            self._writer.close()
            self._writer = None
