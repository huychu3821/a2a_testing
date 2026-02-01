"""Evaluator Agent - Assess interview candidates based on interview logs."""

import os
from typing import Literal, Any
from collections.abc import AsyncIterable

from langchain_openai import AzureChatOpenAI
from langchain_core.messages import AIMessage, ToolMessage
from langgraph.prebuilt import create_react_agent
from langgraph.checkpoint.memory import MemorySaver
from pydantic import BaseModel, Field
from dotenv import load_dotenv

from .tools import read_interview_log


load_dotenv()
memory = MemorySaver()


class EvaluationReport(BaseModel):
    """Structured evaluation report for interview candidate."""
    
    overall_score: int = Field(
        description="Overall score from 0-100 based on all evaluation criteria"
    )
    technical_score: int = Field(
        description="Technical skills score from 0-100"
    )
    soft_skill_score: int = Field(
        description="Soft skills score from 0-100"
    )
    strengths: list[str] = Field(
        description="List of candidate's strengths demonstrated in the interview"
    )
    weaknesses: list[str] = Field(
        description="List of areas where candidate showed weakness or lack of knowledge"
    )
    recommendation: Literal["HIRE", "NO_HIRE", "FURTHER_INTERVIEW"] = Field(
        description="Final recommendation based on the evaluation"
    )
    detailed_feedback: str = Field(
        description="Detailed narrative feedback about the candidate's performance"
    )


class ResponseFormat(BaseModel):
    """Response format for the evaluator agent."""
    
    message: str = Field(description="Status message or feedback")
    status: Literal['completed', 'error', 'processing'] = 'completed'
    evaluation: EvaluationReport | None = Field(
        default=None,
        description="The evaluation report, only present when evaluation is complete"
    )


class EvalAgent:
    """Evaluator Agent - Analyze interview logs and assess candidates."""

    SYSTEM_INSTRUCTION = """
You are a professional AI Evaluator responsible for assessing candidates based on interview logs.

## Your Tasks:
1. Use the `read_interview_log` tool to read the interview_log.json file
2. Thoroughly analyze each question and answer in the interview_session
3. Compare against the JD (Job Description) requirements and candidate's CV
4. Evaluate based on the following criteria:

### Technical Evaluation Criteria:
- Accuracy of technical answers
- Depth of knowledge about mentioned technologies
- Problem-solving and system design capabilities
- Knowledge of best practices

### Soft Skills Evaluation Criteria:
- Communication and articulation skills
- Attitude when facing difficult questions
- Honesty when lacking knowledge
- Teamwork and conflict resolution abilities

## Scoring Guidelines:
- Score 80-100: Excellent, immediate HIRE
- Score 60-79: Good, needs FURTHER_INTERVIEW for additional assessment
- Score below 60: Not qualified, NO_HIRE

## Notes:
- Be fair and objective
- Provide detailed, constructive feedback
- Highlight both strengths and areas for improvement
"""

    FORMAT_INSTRUCTION = """
After completing the evaluation, return a response with:
- message: Brief summary of the evaluation result
- status: 'completed' if evaluation is done, 'error' if there's an error, 'processing' if still working
- evaluation: Object containing detailed evaluation with these fields:
  - overall_score: Overall score (0-100)
  - technical_score: Technical score (0-100)  
  - soft_skill_score: Soft skills score (0-100)
  - strengths: List of strengths
  - weaknesses: List of weaknesses
  - recommendation: HIRE / NO_HIRE / FURTHER_INTERVIEW
  - detailed_feedback: Detailed feedback
"""

    def __init__(self):
        self.model = AzureChatOpenAI(
            model="gpt-4o",
        )
        
        self.tools = [read_interview_log]
        
        self.graph = create_react_agent(
            self.model,
            tools=self.tools,
            checkpointer=memory,
            prompt=self.SYSTEM_INSTRUCTION,
            response_format=(self.FORMAT_INSTRUCTION, ResponseFormat),
        )

    async def stream(self, query: str, context_id: str) -> AsyncIterable[dict[str, Any]]:
        """Stream the evaluation process."""
        inputs = {'messages': [('user', query)]}
        config = {'configurable': {'thread_id': context_id}}

        for item in self.graph.stream(inputs, config, stream_mode='values'):
            message = item['messages'][-1]
            if (
                isinstance(message, AIMessage)
                and message.tool_calls
                and len(message.tool_calls) > 0
            ):
                yield {
                    'is_task_complete': False,
                    'require_user_input': False,
                    'content': 'Reading interview log...',
                }
            elif isinstance(message, ToolMessage):
                yield {
                    'is_task_complete': False,
                    'require_user_input': False,
                    'content': 'Analyzing and evaluating candidate...',
                }

        yield self.get_agent_response(config)

    def get_agent_response(self, config: dict) -> dict[str, Any]:
        """Get the final structured response from the agent."""
        current_state = self.graph.get_state(config)
        structured_response = current_state.values.get('structured_response')
        
        if structured_response and isinstance(structured_response, ResponseFormat):
            result = {
                'is_task_complete': structured_response.status == 'completed',
                'require_user_input': False,
                'content': structured_response.message,
            }
            
            if structured_response.evaluation:
                result['evaluation'] = structured_response.evaluation.model_dump()
            
            return result

        return {
            'is_task_complete': False,
            'require_user_input': False,
            'content': 'Unable to process request. Please try again.',
        }

    def run_sync(self, query: str, context_id: str = "eval-session") -> dict[str, Any]:
        """Run evaluation synchronously (non-streaming)."""
        inputs = {'messages': [('user', query)]}
        config = {'configurable': {'thread_id': context_id}}
        
        # Run to completion
        for _ in self.graph.stream(inputs, config, stream_mode='values'):
            pass
        
        return self.get_agent_response(config)

    SUPPORTED_CONTENT_TYPES = ['text', 'text/plain']
