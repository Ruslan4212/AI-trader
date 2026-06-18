"""Script to seed initial market data."""
import asyncio
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from app.market_data.data_loader import load_market_data

async def main():
    print("Seeding market data...")
    await load_market_data()
    print("Done!")

if __name__ == "__main__":
    asyncio.run(main())
