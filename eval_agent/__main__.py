"""Entry point for Evaluator Agent API server with A2A protocol."""

import logging
import os
import sys

import click
import httpx
import uvicorn

from a2a.server.apps import A2AStarletteApplication
from a2a.server.request_handlers import DefaultRequestHandler
from a2a.server.tasks import (
    BasePushNotificationSender,
    InMemoryPushNotificationConfigStore,
    InMemoryTaskStore,
)
from a2a.types import (
    AgentCapabilities,
    AgentCard,
    AgentSkill,
)
from dotenv import load_dotenv

from .agent import EvalAgent
from .agent_executor import EvalAgentExecutor


load_dotenv()

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class MissingAPIKeyError(Exception):
    """Exception for missing API key."""


@click.command()
@click.option('--host', 'host', default='localhost')
@click.option('--port', 'port', default=10001)
def main(host, port):
    """Starts the Evaluator Agent server."""
    try:
        # Check for Azure OpenAI credentials
        if not os.getenv('AZURE_OPENAI_API_KEY'):
            raise MissingAPIKeyError(
                'AZURE_OPENAI_API_KEY environment variable not set.'
            )
        if not os.getenv('AZURE_OPENAI_ENDPOINT'):
            raise MissingAPIKeyError(
                'AZURE_OPENAI_ENDPOINT environment variable not set.'
            )

        capabilities = AgentCapabilities(streaming=True, push_notifications=True)
        skill = AgentSkill(
            id='evaluate_interview',
            name='Interview Evaluation Tool',
            description='Evaluates candidates based on interview logs and provides detailed assessment with scores and recommendations',
            tags=['interview', 'evaluation', 'hiring', 'assessment'],
            examples=[
                'Evaluate the candidate from interview_log.json',
                'Read the interview log and give me an assessment',
                'What is your evaluation of this candidate?'
            ],
        )
        agent_card = AgentCard(
            name='Evaluator Agent',
            description='Analyzes interview logs and provides comprehensive candidate evaluations with technical scores, soft skill scores, and hiring recommendations',
            url=f'http://{host}:{port}/',
            version='1.0.0',
            default_input_modes=EvalAgent.SUPPORTED_CONTENT_TYPES,
            default_output_modes=EvalAgent.SUPPORTED_CONTENT_TYPES,
            capabilities=capabilities,
            skills=[skill],
        )

        httpx_client = httpx.AsyncClient()
        push_config_store = InMemoryPushNotificationConfigStore()
        push_sender = BasePushNotificationSender(
            httpx_client=httpx_client,
            config_store=push_config_store
        )
        request_handler = DefaultRequestHandler(
            agent_executor=EvalAgentExecutor(),
            task_store=InMemoryTaskStore(),
            push_config_store=push_config_store,
            push_sender=push_sender
        )
        server = A2AStarletteApplication(
            agent_card=agent_card, http_handler=request_handler
        )

        logger.info(f'Starting Evaluator Agent server on http://{host}:{port}')
        uvicorn.run(server.build(), host=host, port=port)

    except MissingAPIKeyError as e:
        logger.error(f'Error: {e}')
        sys.exit(1)
    except Exception as e:
        logger.error(f'An error occurred during server startup: {e}')
        sys.exit(1)


if __name__ == '__main__':
    main()
