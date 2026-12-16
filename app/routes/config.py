"""Routing configuration read/write endpoints."""

from __future__ import annotations

from fastapi import APIRouter, Request

from app.config import RoutingConfig, save_config

router = APIRouter(prefix="/api", tags=["config"])


@router.get("/config", response_model=RoutingConfig)
async def get_config(request: Request) -> RoutingConfig:
    return request.app.state.config


@router.put("/config", response_model=RoutingConfig)
async def update_config(new_config: RoutingConfig, request: Request) -> RoutingConfig:
    save_config(new_config, request.app.state.config_path)
    request.app.state.config = new_config
    return new_config
