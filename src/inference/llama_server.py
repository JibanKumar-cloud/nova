"""llama.cpp Integration — Efficient inference with TurboQuant KV cache compression.

Runs DeepSeek-R1-7B at near-full quality on consumer hardware (8GB GPU / Apple M-series).
Uses Q4_K_M quantization for weights + TurboQuant 4-bit keys / 3-bit values for KV cache.
"""

import subprocess
import os
import json
import logging
import signal
import time
import httpx
from typing import Optional, AsyncIterator
from dataclasses import dataclass

logger = logging.getLogger(__name__)


@dataclass
class LlamaConfig:
    """Configuration for llama.cpp server."""
    model_path: str = ""
    ctx_size: int = 32768          # 32K context (1hr conversation)
    n_gpu_layers: int = 99         # Offload all layers to GPU
    cache_type_k: str = "turbo4"   # TurboQuant 4-bit keys (preserves attention routing)
    cache_type_v: str = "turbo3"   # TurboQuant 3-bit values (safe to compress more)
    host: str = "127.0.0.1"
    port: int = 8081
    n_threads: int = 4             # CPU threads for non-GPU layers
    batch_size: int = 512
    flash_attn: bool = True        # Flash attention for speed
    mlock: bool = True             # Lock model in RAM (prevents swapping)
    
    # Quality settings
    temperature: float = 0.7
    top_p: float = 0.9
    top_k: int = 40
    repeat_penalty: float = 1.1
    
    @property
    def server_url(self) -> str:
        return f"http://{self.host}:{self.port}"


class LlamaServer:
    """Manages llama.cpp server process.
    
    Starts llama-server as a subprocess and communicates via HTTP API.
    Handles model loading, health checks, and graceful shutdown.
    """
    
    def __init__(self, config: LlamaConfig):
        self.config = config
        self.process: Optional[subprocess.Popen] = None
        self._client = httpx.AsyncClient(timeout=120.0)
    
    def start(self) -> bool:
        """Start llama.cpp server."""
        if not self.config.model_path:
            logger.error("No model path configured")
            return False
        
        if not os.path.exists(self.config.model_path):
            logger.error(f"Model not found: {self.config.model_path}")
            return False
        
        cmd = self._build_command()
        logger.info(f"Starting llama.cpp server: {' '.join(cmd)}")
        
        try:
            self.process = subprocess.Popen(
                cmd,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
            )
            
            # Wait for server to be ready
            if self._wait_for_ready(timeout=60):
                logger.info(
                    f"llama.cpp server ready at {self.config.server_url}\n"
                    f"  Model: {os.path.basename(self.config.model_path)}\n"
                    f"  Context: {self.config.ctx_size} tokens\n"
                    f"  KV Cache: keys={self.config.cache_type_k}, values={self.config.cache_type_v}\n"
                    f"  GPU Layers: {self.config.n_gpu_layers}"
                )
                return True
            else:
                logger.error("llama.cpp server failed to start")
                self.stop()
                return False
        
        except FileNotFoundError:
            logger.error(
                "llama-server not found. Install llama.cpp:\n"
                "  git clone https://github.com/ggerganov/llama.cpp\n"
                "  cd llama.cpp && make -j\n"
                "  # or: brew install llama.cpp (macOS)"
            )
            return False
        except Exception as e:
            logger.error(f"Server start failed: {e}")
            return False
    
    def _build_command(self) -> list:
        """Build llama-server command with TurboQuant flags."""
        cmd = [
            "llama-server",
            "--model", self.config.model_path,
            "--ctx-size", str(self.config.ctx_size),
            "--n-gpu-layers", str(self.config.n_gpu_layers),
            "--host", self.config.host,
            "--port", str(self.config.port),
            "--threads", str(self.config.n_threads),
            "--batch-size", str(self.config.batch_size),
        ]
        
        # TurboQuant KV cache compression
        if self.config.cache_type_k:
            cmd.extend(["--cache-type-k", self.config.cache_type_k])
        if self.config.cache_type_v:
            cmd.extend(["--cache-type-v", self.config.cache_type_v])
        
        # Performance flags
        if self.config.flash_attn:
            cmd.append("--flash-attn")
        if self.config.mlock:
            cmd.append("--mlock")
        
        return cmd
    
    def _wait_for_ready(self, timeout: int = 60) -> bool:
        """Wait for server to be ready."""
        start = time.time()
        while time.time() - start < timeout:
            try:
                resp = httpx.get(f"{self.config.server_url}/health", timeout=2)
                if resp.status_code == 200:
                    return True
            except Exception:
                pass
            time.sleep(1)
        return False
    
    def stop(self):
        """Gracefully stop the server."""
        if self.process:
            self.process.send_signal(signal.SIGTERM)
            try:
                self.process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                self.process.kill()
            self.process = None
            logger.info("llama.cpp server stopped")
    
    @property
    def is_running(self) -> bool:
        return self.process is not None and self.process.poll() is None


class LlamaInference:
    """High-level inference client for llama.cpp server.
    
    Handles prompt formatting, streaming responses, and
    DeepSeek-R1-specific features (thinking traces, etc.)
    """
    
    def __init__(self, config: LlamaConfig):
        self.config = config
        self.server = LlamaServer(config)
        self._client = httpx.AsyncClient(timeout=120.0)
    
    def start(self) -> bool:
        """Start the inference server."""
        return self.server.start()
    
    def stop(self):
        """Stop the inference server."""
        self.server.stop()
    
    async def generate(
        self,
        prompt: str,
        max_tokens: int = 512,
        temperature: float = None,
        stop: list = None,
        stream: bool = False,
    ) -> str:
        """Generate a response from the model.
        
        Args:
            prompt: Full prompt with system/user/assistant markers
            max_tokens: Maximum tokens to generate
            temperature: Sampling temperature (None = use config default)
            stop: Stop sequences
            stream: Whether to stream the response
        
        Returns:
            Generated text (thinking traces stripped)
        """
        if not self.server.is_running:
            raise RuntimeError("llama.cpp server not running")
        
        payload = {
            "prompt": prompt,
            "n_predict": max_tokens,
            "temperature": temperature or self.config.temperature,
            "top_p": self.config.top_p,
            "top_k": self.config.top_k,
            "repeat_penalty": self.config.repeat_penalty,
            "stop": stop or ["<|end|>", "<|user|>", "<|system|>"],
            "stream": stream,
        }
        
        if stream:
            return await self._generate_stream(payload)
        else:
            return await self._generate_sync(payload)
    
    async def _generate_sync(self, payload: dict) -> str:
        """Non-streaming generation."""
        try:
            resp = await self._client.post(
                f"{self.config.server_url}/completion",
                json=payload,
            )
            resp.raise_for_status()
            data = resp.json()
            
            content = data.get("content", "")
            return self._strip_thinking(content)
        
        except Exception as e:
            logger.error(f"Generation failed: {e}")
            return ""
    
    async def _generate_stream(self, payload: dict) -> str:
        """Streaming generation — yields tokens as they come."""
        full_response = ""
        
        try:
            async with self._client.stream(
                "POST",
                f"{self.config.server_url}/completion",
                json=payload,
            ) as resp:
                async for line in resp.aiter_lines():
                    if line.startswith("data: "):
                        try:
                            data = json.loads(line[6:])
                            token = data.get("content", "")
                            full_response += token
                            
                            if data.get("stop"):
                                break
                        except json.JSONDecodeError:
                            continue
        except Exception as e:
            logger.error(f"Streaming generation failed: {e}")
        
        return self._strip_thinking(full_response)
    
    async def generate_with_filler(
        self,
        prompt: str,
        filler_callback=None,
        max_tokens: int = 512,
    ) -> str:
        """Generate with filler response for natural conversation.
        
        Sends a quick filler ("Mmhmm...", "Let me think...") via callback
        while the full response generates in the background.
        """
        # Send filler immediately
        if filler_callback:
            await filler_callback("Hmm...")
        
        # Generate full response
        response = await self.generate(prompt, max_tokens=max_tokens)
        
        return response
    
    def _strip_thinking(self, text: str) -> str:
        """Strip DeepSeek-R1 thinking traces, return only final response."""
        if "<think>" in text:
            parts = text.split("</think>")
            if len(parts) > 1:
                return parts[-1].strip()
            return text.replace("<think>", "").strip()
        return text.strip()
    
    async def get_stats(self) -> dict:
        """Get server performance stats."""
        try:
            resp = await self._client.get(f"{self.config.server_url}/health")
            return resp.json()
        except Exception:
            return {}


# ─── Model Download & Conversion ───────────────────────────

def download_gguf_model(
    model_id: str = "deepseek-ai/DeepSeek-R1-Distill-Qwen-7B",
    quantization: str = "Q4_K_M",
    output_dir: str = "./data/models",
) -> str:
    """Download a pre-quantized GGUF model from HuggingFace.
    
    Many models have pre-quantized GGUF versions available,
    so you don't need to convert yourself.
    
    Returns path to the downloaded GGUF file.
    """
    os.makedirs(output_dir, exist_ok=True)
    
    # Common GGUF repos for popular models
    gguf_repos = {
        "deepseek-ai/DeepSeek-R1-Distill-Qwen-7B": {
            "repo": "bartowski/DeepSeek-R1-Distill-Qwen-7B-GGUF",
            "file": f"DeepSeek-R1-Distill-Qwen-7B-{quantization}.gguf",
        },
    }
    
    repo_info = gguf_repos.get(model_id)
    if not repo_info:
        logger.warning(f"No known GGUF repo for {model_id}")
        logger.info("You can convert manually with: python llama.cpp/convert.py")
        return ""
    
    output_path = os.path.join(output_dir, repo_info["file"])
    
    if os.path.exists(output_path):
        logger.info(f"Model already exists: {output_path}")
        return output_path
    
    logger.info(f"Downloading {repo_info['file']} from {repo_info['repo']}...")
    
    try:
        from huggingface_hub import hf_hub_download
        
        path = hf_hub_download(
            repo_id=repo_info["repo"],
            filename=repo_info["file"],
            local_dir=output_dir,
        )
        logger.info(f"Model downloaded: {path}")
        return path
    
    except Exception as e:
        logger.error(f"Download failed: {e}")
        logger.info(
            f"Download manually:\n"
            f"  huggingface-cli download {repo_info['repo']} {repo_info['file']} --local-dir {output_dir}"
        )
        return ""


# ─── Memory Budget Calculator ──────────────────────────────

def calculate_memory_budget(
    model_size_gb: float = 4.5,
    ctx_size: int = 32768,
    kv_bits_k: int = 4,
    kv_bits_v: int = 3,
    n_layers: int = 32,
    n_kv_heads: int = 4,
    head_dim: int = 128,
) -> dict:
    """Calculate memory usage with TurboQuant.
    
    Shows exactly how much RAM/VRAM is needed.
    """
    # KV cache size calculation
    # Per token: 2 (K+V) × n_layers × n_kv_heads × head_dim × bits / 8
    bytes_per_token_k = n_layers * n_kv_heads * head_dim * kv_bits_k / 8
    bytes_per_token_v = n_layers * n_kv_heads * head_dim * kv_bits_v / 8
    bytes_per_token = bytes_per_token_k + bytes_per_token_v
    
    kv_cache_gb = (ctx_size * bytes_per_token) / (1024 ** 3)
    
    # Without TurboQuant (16-bit KV)
    bytes_per_token_fp16 = n_layers * n_kv_heads * head_dim * 16 / 8 * 2
    kv_cache_fp16_gb = (ctx_size * bytes_per_token_fp16) / (1024 ** 3)
    
    total_with_turbo = model_size_gb + kv_cache_gb
    total_without_turbo = model_size_gb + kv_cache_fp16_gb
    savings = total_without_turbo - total_with_turbo
    
    return {
        "model_weights_gb": model_size_gb,
        "kv_cache_turboquant_gb": round(kv_cache_gb, 2),
        "kv_cache_fp16_gb": round(kv_cache_fp16_gb, 2),
        "total_with_turboquant_gb": round(total_with_turbo, 2),
        "total_without_turboquant_gb": round(total_without_turbo, 2),
        "memory_saved_gb": round(savings, 2),
        "compression_ratio": round(kv_cache_fp16_gb / max(kv_cache_gb, 0.01), 1),
        "fits_8gb_gpu": total_with_turbo < 8.0,
        "fits_16gb_gpu": total_with_turbo < 16.0,
        "context_tokens": ctx_size,
        "approx_conversation_hours": round(ctx_size / 500 / 60, 1),
    }


def print_memory_report():
    """Print a detailed memory usage report."""
    configs = [
        ("32K context (1hr conversation)", 32768),
        ("64K context (2hr conversation)", 65536),
        ("128K context (4hr conversation)", 131072),
    ]
    
    print("\n" + "=" * 70)
    print("  Memory Budget Report — DeepSeek-R1-7B Q4_K_M + TurboQuant")
    print("=" * 70)
    
    for label, ctx in configs:
        budget = calculate_memory_budget(ctx_size=ctx)
        print(f"\n  {label}:")
        print(f"    Model weights:        {budget['model_weights_gb']:.1f} GB")
        print(f"    KV cache (TurboQuant): {budget['kv_cache_turboquant_gb']:.2f} GB")
        print(f"    KV cache (FP16):       {budget['kv_cache_fp16_gb']:.2f} GB")
        print(f"    ─────────────────────────────────")
        print(f"    Total (TurboQuant):    {budget['total_with_turboquant_gb']:.1f} GB {'✅ fits 8GB' if budget['fits_8gb_gpu'] else '⚠️ needs 16GB' if budget['fits_16gb_gpu'] else '❌ needs 24GB+'}")
        print(f"    Total (no TurboQuant): {budget['total_without_turboquant_gb']:.1f} GB")
        print(f"    Memory saved:          {budget['memory_saved_gb']:.1f} GB ({budget['compression_ratio']}x compression)")
    
    print("\n" + "=" * 70)
    print("  Device Compatibility:")
    print("    ✅ RTX 3060 12GB  — 32K-64K context")
    print("    ✅ RTX 4060 8GB   — 32K context")
    print("    ✅ Apple M1 8GB   — 32K context")
    print("    ✅ Apple M2 16GB  — 128K context")
    print("    ✅ RTX 3090 24GB  — 128K context + MiniCPM-o simultaneously")
    print("    ✅ Colab T4 16GB  — 64K-128K context")
    print("=" * 70 + "\n")


if __name__ == "__main__":
    print_memory_report()
