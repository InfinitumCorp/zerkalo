import asyncio
from typing import Any, Type, TypeVar
from zerkalo.bottleneck import analyze_bottlenecks, BottleneckReport, format_bottleneck_markdown
from zerkalo.llm import LLM

T = TypeVar("T")

class MockLLM(LLM):
    """Mock LLM that returns a deterministic BottleneckReport."""
    def __init__(self):
        pass

    async def ask(self, prompt: str, schema: Type[T], system: str | None = None) -> T:
        # Return a dummy report matching the schema
        return schema(
            holdouts=[
                {
                    "segment_name": "Rural Voters",
                    "support": 0.3,
                    "oppose": 0.6,
                    "friction_score": 0.8,
                    "primary_objection": "Cost concerns",
                    "suggested_pivot": "Emphasize long-term savings"
                }
            ],
            strategic_summary="The simulation is stalled in rural areas.",
            tactical_recommendation="Shift focus to economic benefits."
        )

def test_analyze_bottlenecks_empty():
    """Test behavior with no timeline data."""
    llm = MockLLM()
    
    async def run():
        return await analyze_bottlenecks({}, [], llm)
    
    report = asyncio.run(run())
    assert report.strategic_summary == "No timeline data available."
    assert len(report.holdouts) == 0

def test_analyze_bottlenecks_logic():
    """Test logic for identifying candidates and calling LLM."""
    llm = MockLLM()
    summary = {"proposition": "New Tax", "goal": 0.6}
    timeline = [
        {
            "round": 1,
            "segments": {
                "Urban": {"support": 0.7, "oppose": 0.2},
                "Rural": {"support": 0.2, "oppose": 0.7}
            },
            "posts": [
                {"segment": "Rural", "content": "Too expensive!"}
            ]
        }
    ]
    
    async def run():
        return await analyze_bottlenecks(summary, timeline, llm)
    
    report = asyncio.run(run())
    assert isinstance(report, BottleneckReport)
    assert len(report.holdouts) == 1
    assert report.holdouts[0].segment_name == "Rural Voters"

def test_format_bottleneck_markdown():
    """Test the markdown formatter."""
    report = BottleneckReport(
        holdouts=[],
        strategic_summary="Summary text",
        tactical_recommendation="Rec text"
    )
    md = format_bottleneck_markdown(report)
    assert "# BOTTLENECK ANALYSIS" in md
    assert "Summary text" in md
    assert "Rec text" in md
    assert "No specific bottlenecks identified." in md

def test_analyze_bottlenecks_all_pass():
    """Test behavior when all segments meet the goal."""
    llm = MockLLM()
    summary = {"proposition": "Free Coffee", "goal": 0.5}
    timeline = [
        {
            "round": 1,
            "segments": {
                "Everyone": {"support": 0.9, "oppose": 0.05}
            },
            "posts": []
        }
    ]
    
    async def run():
        return await analyze_bottlenecks(summary, timeline, llm)
    
    report = asyncio.run(run())
    assert "Goal achieved" in report.strategic_summary
    assert len(report.holdouts) == 0
