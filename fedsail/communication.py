"""Logical payload accounting, independent of experiment configurations.

Counts exclude headers, serialization, initial backbone distribution,
optimizer/checkpoint state, and evaluation. Downlink counts every delivery.
"""
from __future__ import annotations


def _integer(name: str, value: int, minimum: int) -> None:
    if type(value) is not int or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")


def spectral_exchange_bytes(
    input_dimension: int, shared_rank: int, uploads: int, downloads: int,
    value_bytes: int, count_bytes: int,
) -> dict[str, int]:
    """Upload (basis, eigenvalues, count); download a consensus basis.

    uploads/downloads count module-message deliveries. Sum calls for modules
    with different dimensions; the function does not assume training rounds.
    """
    for name, value in (("input_dimension", input_dimension), ("shared_rank", shared_rank),
                        ("value_bytes", value_bytes)):
        _integer(name, value, 1)
    for name, value in (("uploads", uploads), ("downloads", downloads), ("count_bytes", count_bytes)):
        _integer(name, value, 0)
    if shared_rank > input_dimension:
        raise ValueError("shared rank cannot exceed the input dimension")
    upload = uploads * ((input_dimension * shared_rank + shared_rank) * value_bytes + count_bytes)
    download = downloads * input_dimension * shared_rank * value_bytes
    return {"upload": upload, "download": download, "total": upload + download}


def mask_delivery_bytes(total_layers: int, deliveries: int) -> int:
    """One bit per layer, rounded up to whole bytes for each recipient."""
    _integer("total_layers", total_layers, 1)
    _integer("deliveries", deliveries, 0)
    return ((total_layers + 7) // 8) * deliveries


def parameter_exchange_bytes(
    shared_elements: int, uploads: int, downloads: int, value_bytes: int
) -> dict[str, int]:
    """Account for the actual shared baseline tensors, excluding local ones."""
    for name, value in (("shared_elements", shared_elements), ("uploads", uploads), ("downloads", downloads)):
        _integer(name, value, 0)
    _integer("value_bytes", value_bytes, 1)
    upload = shared_elements * uploads * value_bytes
    download = shared_elements * downloads * value_bytes
    return {"upload": upload, "download": download, "total": upload + download}
