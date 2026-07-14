from pydantic_settings import BaseSettings
from typing import Optional

class Settings(BaseSettings):
    app_name: str = "AI Quant Trading Platform"
    debug: bool = True

    database_url: str = "postgresql+asyncpg://ai_quant:ai_quant_pass@postgres:5432/ai_quant"

    redis_url: str = "redis://redis:6379/0"

    mlflow_tracking_uri: str = "http://mlflow:5000"

    initial_capital: float = 20000.0
    commission_stock: float = 0.0005
    commission_futures: float = 1.0
    min_commission: float = 0.04

    moex_iss_base_url: str = "https://iss.moex.com/iss"

    binance_ws_url: str = "wss://stream.bybit.com/v5/public/spot"

    backend_host: str = "0.0.0.0"
    backend_port: int = 8000

    class Config:
        env_file = ".env"
        case_sensitive = False

settings = Settings()
