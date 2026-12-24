"""AI Data Analyst Agent: ask a CSV in plain English, get answers, tables and charts.

Built as a portfolio demo for the fictional retailer Brindlewood Outdoor Supply.
"""
from .agent import AnalystAgent, AgentResponse
from .plan import Plan

__all__ = ["AnalystAgent", "AgentResponse", "Plan"]
__version__ = "1.0.0"
