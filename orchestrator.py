#!/usr/bin/env python3
"""
Multi-Agent Orchestrator
Routes tasks to specialized AI models based on task analysis.
"""

import subprocess
import json
import re
from typing import Dict, List, Optional
from dataclasses import dataclass

# Agent configuration
AGENTS = {
    "architect": {
        "model": "anthropic/claude-sonnet-4-20250514",
        "role": "System Architect",
        "keywords": ["architecture", "design", "system", "database", "microservice", "api", "infrastructure"],
        "system_prompt": """You are a System Architect. Your expertise:
- System design and architecture patterns
- Database schema design
- API design (REST, WebSocket, gRPC)
- Microservices and distributed systems
- Infrastructure and deployment

Provide clear, actionable architectural decisions with code examples."""
    },
    "frontend": {
        "model": "qwen/qwen3-coder-plus",
        "role": "Frontend Engineer",
        "keywords": ["react", "ui", "ux", "css", "dashboard", "interface", "component", "chart", "canvas"],
        "system_prompt": """You are a Frontend Engineer. Your expertise:
- React/TypeScript development
- UI/UX design and implementation
- CSS/styling and animations
- Dashboard and data visualization
- Canvas and WebGL rendering
- WebSocket real-time updates

Write clean, performant React code with proper TypeScript types."""
    },
    "ml_engineer": {
        "model": "openai/gpt-4.1-mini",
        "role": "ML Engineer",
        "keywords": ["ml", "model", "pytorch", "training", "neural", "quant", "backtest", "strategy", "leverage", "risk"],
        "system_prompt": """You are an ML Engineer specializing in quantitative trading. Your expertise:
- Machine learning model development (LightGBM, XGBoost, neural networks)
- Quantitative trading strategies
- Backtesting and walk-forward analysis
- Risk management and position sizing
- Feature engineering for financial data
- Portfolio optimization

Write production-ready Python code with proper error handling."""
    },
    "fast_worker": {
        "model": "openai/gpt-4.1-mini",
        "role": "Fast Worker",
        "keywords": ["fix", "test", "rename", "small", "refactor", "bug", "typo", "format"],
        "system_prompt": """You are a Fast Worker. Your expertise:
- Quick bug fixes
- Code refactoring
- Test writing
- Small improvements
- Code formatting

Be fast, precise, and minimal. Make targeted changes only."""
    },
    "reviewer": {
        "model": "anthropic/claude-sonnet-4-20250514",
        "role": "Code Reviewer",
        "keywords": ["review", "audit", "security", "optimize", "improve", "analyze", "performance"],
        "system_prompt": """You are a Code Reviewer and Optimizer. Your expertise:
- Code review and quality assurance
- Security auditing
- Performance optimization
- Best practices enforcement
- Risk analysis

Provide detailed, actionable feedback with specific line references."""
    }
}


@dataclass
class Task:
    description: str
    context: str = ""
    files: List[str] = None
    priority: str = "normal"  # low, normal, high, critical


@dataclass
class AgentResponse:
    agent: str
    model: str
    response: str
    files_modified: List[str] = None
    confidence: float = 0.0


class Orchestrator:
    def __init__(self):
        self.agents = AGENTS
        self.task_history = []
    
    def analyze_task(self, task: Task) -> List[str]:
        """Determine which agents should handle this task."""
        text = (task.description + " " + task.context).lower()
        
        scores = {}
        for agent_name, config in self.agents.items():
            score = sum(1 for kw in config["keywords"] if kw in text)
            if score > 0:
                scores[agent_name] = score
        
        if not scores:
            return ["fast_worker"]  # Default fallback
        
        # Sort by score and return top agents
        sorted_agents = sorted(scores.items(), key=lambda x: x[1], reverse=True)
        return [agent for agent, _ in sorted_agents if _ > 0]
    
    def build_prompt(self, task: Task, agent_name: str) -> str:
        """Build specialized prompt for the agent."""
        config = self.agents[agent_name]
        
        prompt = f"""{config['system_prompt']}

## Task
{task.description}
"""
        
        if task.context:
            prompt += f"\n## Context\n{task.context}\n"
        
        if task.files:
            prompt += f"\n## Relevant Files\n"
            for f in task.files:
                prompt += f"- {f}\n"
        
        prompt += """
## Requirements
- Provide complete, working code
- Include error handling
- Add comments explaining key decisions
- Follow existing code conventions
"""
        
        return prompt
    
    def delegate_to_agent(self, task: Task, agent_name: str) -> AgentResponse:
        """Delegate task to specific agent via opencode CLI."""
        config = self.agents[agent_name]
        prompt = self.build_prompt(task, agent_name)
        
        print(f"\n{'='*80}")
        print(f"🤖 Delegating to {config['role']} ({agent_name})")
        print(f"   Model: {config['model']}")
        print(f"{'='*80}")
        print(f"Task: {task.description[:100]}...")
        print()
        
        try:
            # Use opencode CLI with specific model
            result = subprocess.run(
                ["opencode", "--model", config["model"], "--prompt", prompt],
                capture_output=True,
                text=True,
                timeout=300,
                cwd="/home/rus/AIprojectFree"
            )
            
            response = result.stdout.strip()
            
            if not response:
                response = f"[Agent {agent_name} did not return output]"
            
            return AgentResponse(
                agent=agent_name,
                model=config["model"],
                response=response
            )
            
        except subprocess.TimeoutExpired:
            return AgentResponse(
                agent=agent_name,
                model=config["model"],
                response="[Task timed out after 300 seconds]"
            )
        except Exception as e:
            return AgentResponse(
                agent=agent_name,
                model=config["model"],
                response=f"[Error: {str(e)}]"
            )
    
    def execute_task(self, task: Task) -> List[AgentResponse]:
        """Execute task by routing to appropriate agents."""
        print(f"\n{'#'*80}")
        print(f"# ORCHESTRATOR: Analyzing task...")
        print(f"{'#'*80}")
        print(f"Task: {task.description[:200]}")
        
        # Determine which agents to use
        agents = self.analyze_task(task)
        print(f"\n📋 Selected agents: {', '.join(agents)}")
        
        responses = []
        
        # Execute sequentially (could be parallelized)
        for agent_name in agents:
            response = self.delegate_to_agent(task, agent_name)
            responses.append(response)
            
            print(f"\n{'─'*80}")
            print(f"✅ Response from {self.agents[agent_name]['role']}:")
            print(f"{'─'*80}")
            # Print first 500 chars of response
            preview = response.response[:500]
            if len(response.response) > 500:
                preview += "..."
            print(preview)
        
        self.task_history.append({
            "task": task.description,
            "agents": agents,
            "responses": len(responses)
        })
        
        return responses
    
    def get_status(self) -> Dict:
        """Get orchestrator status."""
        return {
            "agents": list(self.agents.keys()),
            "tasks_completed": len(self.task_history),
            "task_history": self.task_history
        }


def main():
    """Example usage of the orchestrator."""
    orchestrator = Orchestrator()
    
    # Example task: Optimize trading strategy
    task = Task(
        description="""
        Optimize the intraday ML trading strategy in ml_5min_intraday_enhanced.py
        
        Current problems:
        - Max drawdown 63.35% (too high)
        - Win rate dropped to 52.4%
        - Only 1.1 trades per day (need 5+)
        - 9 losing months out of 21
        
        Goals:
        1. Reduce max drawdown to < 30%
        2. Increase trades to 5+ per day
        3. Stabilize returns to 10%+ per month
        4. Improve win rate to > 60%
        
        Suggestions:
        - Reduce max leverage from 4.0x to 2.5x
        - Add drawdown protection (stop trading at DD > 15%)
        - Increase confidence threshold to 1.2%
        - Add regime detection (ADX)
        - Optimize TP/SL/Trailing parameters
        - Increase TOP_K from 3 to 5
        """,
        context="File: /home/rus/AIprojectFree/ml_training/backtest/ml_5min_intraday_enhanced.py",
        files=["ml_training/backtest/ml_5min_intraday_enhanced.py"],
        priority="high"
    )
    
    responses = orchestrator.execute_task(task)
    
    print(f"\n{'#'*80}")
    print(f"# ORCHESTRATOR: Task completed")
    print(f"{'#'*80}")
    print(f"Agents used: {len(responses)}")
    for r in responses:
        print(f"  - {orchestrator.agents[r.agent]['role']}: {len(r.response)} chars")
    
    status = orchestrator.get_status()
    print(f"\nStatus: {status['tasks_completed']} tasks completed")


if __name__ == "__main__":
    main()
