"""Shared singleton SMC service instance used by trading loop and API."""
from app.ml.smc_trading_service import SMCService

smc_service = SMCService()
