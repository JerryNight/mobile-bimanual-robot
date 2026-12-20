"""Optional thin Episode event sink for experiment instrumentation.

Disabled unless both episode_id and events_path ROS parameters are set.
It only observes and logs; it never changes task decisions or motion commands.
"""
from __future__ import annotations

import json
import os
import time
from pathlib import Path
from typing import Any


class EpisodeEventSink:
    def __init__(self, path: str, episode_id: str):
        if not episode_id:
            raise ValueError('episode_id must be non-empty')
        self.episode_id = episode_id
        self.path = Path(os.path.expanduser(path))
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._seq = 0
        self._fh = self.path.open('a', encoding='utf-8', buffering=1)

    def emit(self, *, stage, event, status, sim_time_ns, wall_time_ns,
             attempt_index, payload=None):
        record = {
            'schema_version': '0.1',
            'episode_id': self.episode_id,
            'seq': self._seq,
            'sim_time_ns': int(max(0, sim_time_ns)),
            'wall_time_ns': int(max(0, wall_time_ns or time.time_ns())),
            'attempt_index': int(max(1, attempt_index)),
            'stage': str(stage),
            'event': str(event),
            'status': str(status),
            'payload': payload or {},
        }
        self._fh.write(json.dumps(record, ensure_ascii=False, separators=(',', ':')) + '\n')
        self._fh.flush()
        self._seq += 1
        return self._seq - 1

    def close(self):
        try:
            self._fh.close()
        except Exception:
            pass
