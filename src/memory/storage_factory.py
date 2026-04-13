"""Storage Factory — Switches between local and production storage."""

from .local_storage import LocalStorage
from .prod_storage import ProdStorage


class StorageFactory:
    """Creates the appropriate storage backend based on config."""
    
    @staticmethod
    def create(config: dict):
        mode = config.get("mode", "local")
        
        if mode == "local":
            storage_path = config.get("local", {}).get("storage_path", "./data")
            return LocalStorage(storage_path)
        elif mode == "prod":
            return ProdStorage(config.get("prod", {}))
        else:
            raise ValueError(f"Unknown storage mode: {mode}")
