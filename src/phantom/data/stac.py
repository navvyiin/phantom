"""Configurable STAC search adapter. Provider-specific credentials are supplied by the user."""
from __future__ import annotations
from datetime import datetime
from typing import Any


def search_stac_items(api_url: str, *, bbox: list[float] | None = None, datetime_range: str | None = None, collections: list[str] | None = None, limit: int = 100, query: dict[str, Any] | None = None) -> list[dict[str, Any]]:
    """Search a STAC API and return serialisable scene/asset metadata.

    `datetime_range` follows STAC datetime syntax. Authentication/protected asset
    signing remains configured for each provider rather than hard-coded here.
    """
    if not api_url or limit < 1:
        raise ValueError("api_url is required and limit must be positive")
    try:
        from pystac_client import Client
    except ImportError as exc:  # pragma: no cover
        raise ImportError("STAC search requires the geo extra") from exc
    catalog = Client.open(api_url)
    search = catalog.search(bbox=bbox, datetime=datetime_range, collections=collections, limit=limit, query=query)
    records: list[dict[str, Any]] = []
    for item in search.items():
        props = dict(item.properties)
        records.append({"scene_id": item.id, "collection": item.collection_id, "geometry": item.geometry, "bbox": item.bbox, "datetime": props.get("datetime"), "properties": props, "assets": {name: {"href": asset.href, "type": asset.media_type, "roles": asset.roles, "title": asset.title} for name, asset in item.assets.items()}, "stac_item": item.to_dict()})
    return records
