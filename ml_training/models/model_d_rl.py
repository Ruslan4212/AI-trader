import numpy as np
import gymnasium as gym
from gymnasium import spaces
from typing import Dict, Tuple, Optional
import mlflow
import json
import warnings
warnings.filterwarnings("ignore")

try:
    from stable_baselines3 import PPO, SAC
    from stable_baselines3.common.vec_env import DummyVecEnv
    from stable_baselines3.common.callbacks import EvalCallback
    SB3_AVAILABLE = True
except ImportError:
    SB3_AVAILABLE = False
    print("WARNING: stable-baselines3 not installed. RL agent will use mock.")


class VirtualTradingEnv(gym.Env):
    """Gymnasium environment for reinforcement learning trading agent."""
    
    def __init__(
        self,
        price_data: np.ndarray,
        features: np.ndarray,
        initial_balance: float = 20000.0,
        commission_rate: float = 0.0005,
        max_position_pct: float = 0.30,
        risk_per_trade_pct: float = 0.02,
    ):
        super().__init__()
        self.price_data = price_data
        self.features = features
        self.initial_balance = initial_balance
        self.commission_rate = commission_rate
        self.max_position_pct = max_position_pct
        self.risk_per_trade_pct = risk_per_trade_pct
        
        self.n_timesteps = len(price_data)
        self.current_step = 0
        
        # State: [balance, position_size, avg_entry, current_price, unrealized_pnl,
        #         features...]
        n_features = features.shape[1] if features.ndim > 1 else 10
        self.observation_space = spaces.Box(
            low=-np.inf, high=np.inf, shape=(5 + n_features,), dtype=np.float32
        )
        
        # Actions: 0=HOLD, 1=BUY, 2=SELL, 3=CLOSE
        self.action_space = spaces.Discrete(4)
        
        self.reset()
    
    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        self.current_step = 0
        self.balance = self.initial_balance
        self.position = 0
        self.avg_entry = 0.0
        self.total_pnl = 0.0
        self.trade_count = 0
        self.peak_balance = self.initial_balance
        return self._get_obs(), {}
    
    def _get_obs(self):
        current_price = self.price_data[self.current_step]
        if self.current_step < self.features.shape[0]:
            feat = self.features[self.current_step]
        else:
            feat = np.zeros(self.features.shape[1] if self.features.ndim > 1 else 10)
        
        position_value = self.position * current_price
        unrealized_pnl = position_value - (self.position * self.avg_entry) if self.position > 0 else 0.0
        
        obs = np.concatenate([
            [self.balance / self.initial_balance],
            [self.position / 1000.0],
            [self.avg_entry / current_price if self.avg_entry > 0 else 0.0],
            [current_price / self.initial_balance * 100],
            [unrealized_pnl / self.initial_balance],
            feat.flatten()[:10] if isinstance(feat, np.ndarray) else np.zeros(10),
        ]).astype(np.float32)
        
        return obs[:self.observation_space.shape[0]]  # Trim to match space
    
    def step(self, action: int):
        current_price = self.price_data[self.current_step]
        next_price = self.price_data[min(self.current_step + 1, self.n_timesteps - 1)]
        
        reward = 0.0
        done = False
        
        if action == 1:  # BUY
            if self.position == 0:
                max_position_value = self.balance * self.max_position_pct
                risk_amount = self.balance * self.risk_per_trade_pct
                position_size = int(min(
                    max_position_value / current_price,
                    risk_amount / (current_price * 0.02),
                ))
                if position_size > 0:
                    cost = position_size * current_price * (1 + self.commission_rate)
                    if cost <= self.balance:
                        self.balance -= cost
                        self.position = position_size
                        self.avg_entry = current_price
                        reward = -self.commission_rate * position_size * current_price / 100
        
        elif action == 2:  # SELL
            if self.position > 0:
                proceeds = self.position * current_price * (1 - self.commission_rate)
                pnl = proceeds - (self.position * self.avg_entry)
                self.balance += proceeds
                self.total_pnl += pnl
                self.trade_count += 1
                reward = pnl / self.initial_balance * 100
                self.position = 0
                self.avg_entry = 0.0
        
        elif action == 3:  # CLOSE (same as SELL)
            if self.position > 0:
                proceeds = self.position * current_price * (1 - self.commission_rate)
                pnl = proceeds - (self.position * self.avg_entry)
                self.balance += proceeds
                self.total_pnl += pnl
                self.trade_count += 1
                reward = pnl / self.initial_balance * 100
                self.position = 0
                self.avg_entry = 0.0
        
        # Drawdown penalty
        current_equity = self.balance + self.position * current_price
        if current_equity > self.peak_balance:
            self.peak_balance = current_equity
        drawdown = (self.peak_balance - current_equity) / self.peak_balance
        if drawdown > 0.05:
            reward -= drawdown * 10
        
        # Step forward
        self.current_step += 1
        if self.current_step >= self.n_timesteps - 1:
            done = True
            # Close position at end
            if self.position > 0:
                proceeds = self.position * current_price * (1 - self.commission_rate)
                pnl = proceeds - (self.position * self.avg_entry)
                self.balance += proceeds
                self.total_pnl += pnl
                self.position = 0
        
        return self._get_obs(), reward, done, False, {}
    
    def render(self):
        pass


class RLAgentTrainer:
    def __init__(self, config: dict):
        self.config = config
        self.model = None
        self.env = None
    
    def train(self, price_data: np.ndarray, features: np.ndarray) -> Dict:
        rl_cfg = self.config["models"]["rl"]
        
        def make_env():
            return VirtualTradingEnv(
                price_data=price_data,
                features=features,
                initial_balance=self.config["backtest"]["initial_capital"],
                commission_rate=self.config["backtest"]["commission_rate"],
            )
        
        if SB3_AVAILABLE:
            self.env = DummyVecEnv([make_env])
            
            if rl_cfg["algorithm"] == "PPO":
                self.model = PPO(
                    "MlpPolicy",
                    self.env,
                    learning_rate=rl_cfg["learning_rate"],
                    batch_size=rl_cfg["batch_size"],
                    n_steps=rl_cfg["n_steps"],
                    verbose=0,
                    tensorboard_log="./logs/rl",
                )
            else:
                self.model = SAC(
                    "MlpPolicy",
                    self.env,
                    learning_rate=rl_cfg["learning_rate"],
                    batch_size=rl_cfg["batch_size"],
                    verbose=0,
                    tensorboard_log="./logs/rl",
                )
            
            mlflow.set_experiment("rl_agent")
            with mlflow.start_run(run_name=f"{rl_cfg['algorithm']}_training") as run:
                mlflow.log_params(rl_cfg)
                
                self.model.learn(
                    total_timesteps=rl_cfg["total_timesteps"],
                    progress_bar=True,
                )
                
                # Evaluate
                eval_env = DummyVecEnv([make_env])
                obs = eval_env.reset()
                total_reward = 0
                for _ in range(len(price_data) - 1):
                    action, _ = self.model.predict(obs, deterministic=True)
                    obs, reward, done, _ = eval_env.step(action)
                    total_reward += reward[0]
                
                mlflow.log_metric("total_reward", total_reward)
                print(f"RL training complete. Total reward: {total_reward:.2f}")
                
                return {"run_id": run.info.run_id, "total_reward": total_reward}
        else:
            print("stable-baselines3 not available. Using mock RL agent.")
            return {"run_id": "mock", "total_reward": 0.0}
    
    def predict(self, obs: np.ndarray) -> int:
        if self.model is not None:
            action, _ = self.model.predict(obs, deterministic=True)
            return int(action)
        return 0  # HOLD
    
    def save(self, path: str):
        if self.model is not None:
            self.model.save(f"{path}/rl_model.zip")
    
    def load(self, path: str):
        if SB3_AVAILABLE:
            env = VirtualTradingEnv(
                price_data=np.zeros(100),
                features=np.zeros((100, 10)),
            )
            self.model = PPO.load(f"{path}/rl_model.zip")
