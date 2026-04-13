"""Logger — Observability, tracing, and monitoring."""

import json
import os
import logging
from datetime import datetime
from typing import Optional


def setup_logging(config: dict):
    """Configure logging for the entire application."""
    log_config = config.get("logging", {})
    level = getattr(logging, log_config.get("level", "INFO"))
    log_file = log_config.get("log_file", "./logs/nova.log")
    
    os.makedirs(os.path.dirname(log_file), exist_ok=True)
    
    formatter = logging.Formatter(
        "%(asctime)s | %(name)-30s | %(levelname)-7s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S"
    )
    
    # File handler
    file_handler = logging.FileHandler(log_file)
    file_handler.setFormatter(formatter)
    
    # Console handler
    console_handler = logging.StreamHandler()
    console_handler.setFormatter(formatter)
    
    # Root logger
    root = logging.getLogger("nova")
    root.setLevel(level)
    root.addHandler(file_handler)
    root.addHandler(console_handler)
    
    return root


class InteractionTracer:
    """Traces every agent decision for observability.
    
    Logs:
    - LLM calls (prompt, response, latency)
    - RL actions (state, action, reward)
    - Safety events (crisis detection, vetoes)
    - Tool actions (what was executed, results)
    - Permission checks
    """
    
    def __init__(self, config: dict, storage_path: str = "./data"):
        self.config = config.get("logging", {})
        self.storage_path = storage_path
        self.traces = []
    
    def trace_interaction(self, user_id: str, session_id: str, trace_data: list):
        """Store a complete interaction trace."""
        entry = {
            "user_id": user_id,
            "session_id": session_id,
            "timestamp": datetime.now().isoformat(),
            "trace": trace_data,
        }
        self.traces.append(entry)
        
        # Save to disk
        if self.config.get("log_agent_decisions"):
            self._save_trace(user_id, session_id, entry)
    
    def _save_trace(self, user_id: str, session_id: str, entry: dict):
        trace_dir = os.path.join(self.storage_path, "users", user_id, "traces")
        os.makedirs(trace_dir, exist_ok=True)
        
        path = os.path.join(trace_dir, f"{session_id}.jsonl")
        with open(path, "a") as f:
            f.write(json.dumps(entry) + "\n")
