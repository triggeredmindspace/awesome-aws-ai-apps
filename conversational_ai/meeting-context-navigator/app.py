import os
import json
import logging
import re
import uuid
import time
import random
import secrets
from datetime import datetime, timedelta
from decimal import Decimal
from typing import List, Dict, Any, Optional, Tuple, Callable, TypeVar
from dataclasses import dataclass, asdict
from enum import Enum
from functools import wraps
from contextvars import ContextVar

import boto3
from botocore.exceptions import ClientError, BotoCoreError
from fastapi import FastAPI, HTTPException, Header, Request, Response
from pydantic import BaseModel, Field, ConfigDict
from langchain_aws import BedrockEmbeddings
from langchain_community.vectorstores import OpenSearchVectorSearch
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document
from opensearchpy import OpenSearch, RequestsHttpConnection, AWSV4SignerAuth
from opensearchpy.exceptions import OpenSearchException, ConnectionError as OSConnectionError

# Correlation ID context variable for request tracing
correlation_id_var: ContextVar[str] = ContextVar('correlation_id', default='')


class JSONFormatter(logging.Formatter):
    """JSON log formatter with correlation ID support."""
    
    def format(self, record: logging.LogRecord) -> str:
        log_data = {
            'timestamp': datetime.utcnow().isoformat() + 'Z',
            'level': record.levelname,
            'logger': record.name,
            'message': record.getMessage(),
            'module': record.module,
            'function': record.funcName,
            'line': record.lineno,
        }
        
        # Add correlation ID if available
        correlation_id = correlation_id_var.get()
        if correlation_id:
            log_data['correlation_id'] = correlation_id
        
        # Add extra fields from record
        for key, value in record.__dict__.items():
            if key not in ('name', 'msg', 'args', 'created', 'filename', 'funcName',
                          'levelname', 'levelno', 'lineno', 'module', 'msecs',
                          'message', 'msg', 'name', 'pathname', 'process',
                          'processName', 'relativeCreated', 'thread', 'threadName',
                          'exc_info', 'exc_text', 'stack_info'):
                log_data[key] = value
        
        # Add exception info if present
        if record.exc_info:
            log_data['exception'] = self.formatException(record.exc_info)
        
        return json.dumps(log_data, default=str)


def setup_logging():
    """Configure structured JSON logging."""
    handler = logging.StreamHandler()
    handler.setFormatter(JSONFormatter())
    
    root_logger = logging.getLogger()
    root_logger.handlers = [handler]
    root_logger.setLevel(logging.INFO)
    
    # Reduce noise from third-party libraries
    logging.getLogger('botocore').setLevel(logging.WARNING)
    logging.getLogger('urllib3').setLevel(logging.WARNING)
    logging.getLogger('opensearchpy').setLevel(logging.WARNING)


setup_logging()
logger = logging.getLogger(__name__)

# Type variable for retry decorator
T = TypeVar('T')


def retry_with_backoff(
    max_attempts: int = 3,
    base_delay: float = 1.0,
    max_delay: float = 30.0,
    exponential_base: float = 2.0,
    jitter: bool = True,
    retryable_exceptions: Tuple[type, ...] = (ClientError, BotoCoreError, OSConnectionError, OpenSearchException)
) -> Callable[[Callable[..., T]], Callable[..., T]]:
    """
    Decorator that retries a function with exponential backoff and optional jitter.
    
    Args:
        max_attempts: Maximum number of attempts (including the first)
        base_delay: Initial delay in seconds
        max_delay: Maximum delay in seconds
        exponential_base: Base for exponential backoff
        jitter: Whether to add random jitter to delay
        retryable_exceptions: Exception types that trigger a retry
    """
    def decorator(func: Callable[..., T]) -> Callable[..., T]:
        @wraps(func)
        def wrapper(*args: Any, **kwargs: Any) -> T:
            last_exception = None
            for attempt in range(1, max_attempts + 1):
                try:
                    return func(*args, **kwargs)
                except retryable_exceptions as e:
                    last_exception = e
                    # Check if error is retryable (e.g., throttling, transient network)
                    if isinstance(e, ClientError):
                        error_code = e.response.get('Error', {}).get('Code', '')
                        # Don't retry client errors that won't succeed on retry
                        if error_code in ('ValidationException', 'AccessDeniedException', 
                                          'ResourceNotFoundException', 'ConditionalCheckFailedException'):
                            logger.error(f"Non-retryable error in {func.__name__}: {error_code}")
                            raise
                    
                    if attempt == max_attempts:
                        logger.error(f"All {max_attempts} attempts failed for {func.__name__}: {last_exception}")
                        raise
                    
                    # Calculate delay with exponential backoff
                    delay = min(base_delay * (exponential_base ** (attempt - 1)), max_delay)
                    if jitter:
                        delay *= (0.5 + random.random())  # Jitter between 0.5x and 1.5x
                    
                    logger.warning(
                        f"Attempt {attempt}/{max_attempts} failed for {func.__name__}: {last_exception}. "
                        f"Retrying in {delay:.2f}s..."
                    )
                    time.sleep(delay)
            
            # This should never be reached, but just in case
            raise last_exception
        return wrapper
    return decorator


class MeetingType(Enum):
    """Enumeration of meeting types."""
    STANDUP = "standup"
    PLANNING = "planning"
    REVIEW = "review"
    RETROSPECTIVE = "retrospective"
    ONE_ON_ONE = "one_on_one"
    ALL_HANDS = "all_hands"
    OTHER = "other"


@dataclass
class MeetingMetadata:
    """Data class for meeting metadata."""
    meeting_id: str
    title: str
    date: datetime
    duration_minutes: int
    participants: List[str]
    meeting_type: MeetingType
    organizer: str
    calendar_event_id: Optional[str] = None
    tags: List[str] = None

    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary for storage."""
        data = asdict(self)
        data['date'] = self.date.isoformat()
        data['meeting_type'] = self.meeting_type.value
        return data


@dataclass
class ActionItem:
    """Data class for action items."""
    action_id: str
    meeting_id: str
    description: str
    assignee: str
    due_date: Optional[datetime]
    status: str
    timestamp: float
    context: str


@dataclass
class Decision:
    """Data class for decisions."""
    decision_id: str
    meeting_id: str
    description: str
    decision_maker: str
    timestamp: float
    context: str
    impact: str


class AWSConfig:
    """AWS service configuration and client management."""
    
    def __init__(self):
        """Initialize AWS clients with proper configuration."""
        self.region = os.environ.get('AWS_REGION', 'us-east-1')
        self.session = boto3.Session(region_name=self.region)
        
        # Retry configuration from environment
        self.max_retries = int(os.environ.get('AWS_MAX_RETRIES', '3'))
        self.retry_base_delay = float(os.environ.get('AWS_RETRY_BASE_DELAY', '1.0'))
        self.retry_max_delay = float(os.environ.get('AWS_RETRY_MAX_DELAY', '30.0'))
        
        # Initialize clients with retry configuration
        retry_config = boto3.retry.RetryConfig(
            max_attempts=self.max_retries,
            mode='adaptive'
        )
        
        self.s3_client = self.session.client('s3', config=boto3.session.Config(retries=retry_config))
        self.dynamodb = self.session.resource('dynamodb', config=boto3.session.Config(retries=retry_config))
        self.lambda_client = self.session.client('lambda', config=boto3.session.Config(retries=retry_config))
        self.stepfunctions_client = self.session.client('stepfunctions', config=boto3.session.Config(retries=retry_config))
        self.bedrock_runtime = self.session.client('bedrock-runtime', config=boto3.session.Config(retries=retry_config))
        self.eventbridge_client = self.session.client('events', config=boto3.session.Config(retries=retry_config))
        
        # Configuration from environment
        self.s3_bucket = os.environ.get('MEETING_TRANSCRIPTS_BUCKET')
        self.dynamodb_table = os.environ.get('MEETING_METADATA_TABLE')
        self.opensearch_endpoint = os.environ.get('OPENSEARCH_ENDPOINT')
        self.opensearch_index = os.environ.get('OPENSEARCH_INDEX', 'meeting-transcripts')
        self.step_function_arn = os.environ.get('PROCESSING_STEP_FUNCTION_ARN')
        
        # Validate required configuration
        self._validate_config()
    
    def _validate_config(self):
        """Validate required environment variables are set."""
        required_vars = [
            'MEETING_TRANSCRIPTS_BUCKET',
            'MEETING_METADATA_TABLE',
            'OPENSEARCH_ENDPOINT'
        ]
        missing = [var for var in required_vars if not os.environ.get(var)]
        if missing:
            raise ValueError(f"Missing required environment variables: {', '.join(missing)}")


class OpenSearchManager:
    """Manages OpenSearch operations for semantic search."""
    
    def __init__(self, config: AWSConfig):
        """Initialize OpenSearch client and vector store."""
        self.config = config
        self.session = config.session
        
        # Initialize OpenSearch client with credential provider
        self.client = OpenSearch(
            hosts=[{'host': config.opensearch_endpoint, 'port': 443}],
            http_auth=self._get_auth(),
            use_ssl=True,
            verify_certs=True,
            connection_class=RequestsHttpConnection,
            timeout=30,
            max_retries=config.max_retries,
            retry_on_timeout=True
        )
        
        # Initialize embeddings
        self.embeddings = BedrockEmbeddings(
            client=config.bedrock_runtime,
            model_id="amazon.titan-embed-text-v1"
        )
        
        # Initialize vector store
        self.vector_store = OpenSearchVectorSearch(
            opensearch_url=f"https://{config.opensearch_endpoint}",
            index_name=config.opensearch_index,
            embedding_function=self.embeddings,
            http_auth=self._get_auth(),
            use_ssl=True,
            verify_certs=True,
            connection_class=RequestsHttpConnection,
            timeout=30
        )
    
    def _get_auth(self):
        """Get AWS authentication for OpenSearch with automatic credential refresh."""
        return AWSV4SignerAuth(
            self.session.get_credentials(),
            self.config.region,
            'es'
        )
    
    @retry_with_backoff(max_attempts=3, base_delay=1.0, max_delay=10.0)
    def create_index_if_not_exists(self):
        """Create OpenSearch index with proper mappings if it doesn't exist."""
        index_body = {
            "settings": {
                "index": {
                    "number_of_shards": 2,
                    "number_of_replicas": 1,
                    "knn": True
                }
            },
            "mappings": {
                "properties": {
                    "text": {"type": "text"},
                    "vector_field": {
                        "type": "knn_vector",
                        "dimension": 1536
                    },
                    "meeting_id": {"type": "keyword"},
                    "timestamp": {"type": "float"},
                    "speaker": {"type": "keyword"},
                    "meeting_date": {"type": "date"},
                    "participants": {"type": "keyword"},
                    "meeting_type": {"type": "keyword"}
                }
            }
        }
        
        try:
            if not self.client.indices.exists(index=self.config.opensearch_index):
                self.client.indices.create(
                    index=self.config.opensearch_index,
                    body=index_body
                )
                logger.info(f"Created index: {self.config.opensearch_index}")
        except Exception as e:
            logger.error(f"Error creating index: {str(e)}")
            raise
    
    @retry_with_backoff(max_attempts=3, base_delay=2.0, max_delay=20.0)
    def index_transcript(self, meeting_id: str, transcript: str, 
                        metadata: MeetingMetadata, chunks: List[Dict[str, Any]]):
        """Index meeting transcript chunks with metadata."""
        try:
            documents = []
            for chunk in chunks:
                doc_metadata = {
                    'meeting_id': meeting_id,
                    'timestamp': chunk['timestamp'],
                    'speaker': chunk.get('speaker', 'Unknown'),
                    'meeting_date': metadata.date.isoformat(),
                    'participants': metadata.participants,
                    'meeting_type': metadata.meeting_type.value,
                    'meeting_title': metadata.title
                }
                documents.append(Document(
                    page_content=chunk['text'],
                    metadata=doc_metadata
                ))
            
            # Add documents to vector store
            self.vector_store.add_documents(documents)
            logger.info(f"Indexed {len(documents)} chunks for meeting {meeting_id}")
            
        except Exception as e:
            logger.error(f"Error indexing transcript: {str(e)}")
            raise
    
    @retry_with_backoff(max_attempts=3, base_delay=1.0, max_delay=15.0)
    def search(self, query: str, filters: Optional[Dict[str, Any]] = None, 
               k: int = 5) -> List[Document]:
        """Perform semantic search with optional filters."""
        try:
            # Build filter query
            filter_query = []
            if filters:
                if 'meeting_ids' in filters:
                    filter_query.append({
                        "terms": {"meeting_id": filters['meeting_ids']}
                    })
                if 'date_range' in filters:
                    filter_query.append({
                        "range": {
                            "meeting_date": {
                                "gte": filters['date_range']['start'],
                                "lte": filters['date_range']['end']
                            }
                        }
                    })
                if 'participants' in filters:
                    filter_query.append({
                        "terms": {"participants": filters['participants']}
                    })
                if 'meeting_type' in filters:
                    filter_query.append({
                        "term": {"meeting_type": filters['meeting_type']}
                    })
            
            # Perform search
            results = self.vector_store.similarity_search(
                query,
                k=k,
                filter=filter_query if filter_query else None
            )
            
            return results
            
        except Exception as e:
            logger.error(f"Error searching: {str(e)}")
            raise


class DynamoDBManager:
    """Manages DynamoDB operations for meeting metadata and structured data."""
    
    def __init__(self, config: AWSConfig):
        """Initialize DynamoDB manager."""
        self.config = config
        self.table = config.dynamodb.Table(config.dynamodb_table)
    
    @retry_with_backoff(max_attempts=3, base_delay=0.5, max_delay=10.0)
    def store_meeting_metadata(self, metadata: MeetingMetadata):
        """Store meeting metadata in DynamoDB."""
        try:
            item = metadata.to_dict()
            item['pk'] = f"MEETING#{metadata.meeting_id}"
            item['sk'] = "METADATA"
            item['gsi1pk'] = "MEETINGS"
            item['gsi1sk'] = f"{metadata.date.strftime('%Y-%m-%d')}#{metadata.meeting_id}"
            
            self.table.put_item(Item=item)
            logger.info(f"Stored metadata for meeting {metadata.meeting_id}")
            
        except ClientError as e:
            logger.error(f"Error storing meeting metadata: {str(e)}")
            raise
    
    @retry_with_backoff(max_attempts=3, base_delay=0.5, max_delay=10.0)
    def store_action_items(self, action_items: List[ActionItem]):
        """Store extracted action items."""
        try:
            with self.table.batch_writer() as batch:
                for item in action_items:
                    dynamo_item = {
                        'pk': f"MEETING#{item.meeting_id}",
                        'sk': f"ACTION#{item.action_id}",
                        'gsi1pk': f"ASSIGNEE#{item.assignee}",
                        'gsi1sk': item.due_date.isoformat() if item.due_date else 'NO_DUE_DATE',
                        'action_id': item.action_id,
                        'meeting_id': item.meeting_id,
                        'description': item.description,
                        'assignee': item.assignee,
                        'status': item.status,
                        'timestamp': Decimal(str(item.timestamp)),
                        'context': item.context
                    }
                    batch.put_item(Item=dynamo_item)
            
            logger.info(f"Stored {len(action_items)} action items")
            
        except ClientError as e:
            logger.error(f"Error storing action items: {str(e)}")
            raise
    
    @retry_with_backoff(max_attempts=3, base_delay=0.5, max_delay=10.0)
    def store_decisions(self, decisions: List[Decision]):
        """Store extracted decisions."""
        try:
            with self.table.batch_writer() as batch:
                for decision in decisions:
                    dynamo_item = {
                        'pk': f"MEETING#{decision.meeting_id}",
                        'sk': f"DECISION#{decision.decision_id}",
                        'gsi1pk': f"DECISION_MAKER#{decision.decision_maker}",
                        'gsi1sk': decision.meeting_id,
                        'decision_id': decision.decision_id,
                        'meeting_id': decision.meeting_id,
                        'description': decision.description,
                        'decision_maker': decision.decision_maker,
                        'timestamp': Decimal(str(decision.timestamp)),
                        'context': decision.context,
                        'impact': decision.impact
                    }
                    batch.put_item(Item=dynamo_item)
            
            logger.info(f"Stored {len(decisions)} decisions")
            
        except ClientError as e:
            logger.error(f"Error storing decisions: {str(e)}")
            raise
    
    @retry_with_backoff(max_attempts=3, base_delay=0.5, max_delay=5.0)
    def get_meeting_metadata(self, meeting_id: str) -> Optional[Dict[str, Any]]:
        """Retrieve meeting metadata."""
        try:
            response = self.table.get_item(
                Key={
                    'pk': f"MEETING#{meeting_id}",
                    'sk': "METADATA"
                }
            )
            return response.get('Item')
            
        except ClientError as e:
            logger.error(f"Error retrieving meeting metadata: {str(e)}")
            return None
    
    @retry_with_backoff(max_attempts=3, base_delay=0.5, max_delay=5.0)
    def query_action_items_by_assignee(self, assignee: str, 
                                       status: Optional[str] = None) -> List[Dict[str, Any]]:
        """Query action items by assignee."""
        try:
            query_params = {
                'IndexName': 'GSI1',
                'KeyConditionExpression': 'gsi1pk = :pk',
                'ExpressionAttributeValues': {
                    ':pk': f"ASSIGNEE#{assignee}"
                }
            }
            
            if status:
                query_params['FilterExpression'] = '#status = :status'
                query_params['ExpressionAttributeNames'] = {'#status': 'status'}
                query_params['ExpressionAttributeValues'][':status'] = status
            
            response = self.table.query(**query_params)
            return response.get('Items', [])
            
        except ClientError as e:
            logger.error(f"Error querying action items: {str(e)}")
            return []
    
    @retry_with_backoff(max_attempts=3, base_delay=0.5, max_delay=5.0)
    def query_meetings_by_date_range(self, start_date: datetime, 
                                     end_date: datetime) -> List[Dict[str, Any]]:
        """Query meetings by date range using a single query on GSI1."""
        # Handle case where start_date > end_date to prevent unexpected behavior
        if start_date > end_date:
            logger.warning(f"start_date {start_date} is after end_date {end_date}, returning empty list")
            return []
            
        try:
            meetings = []
            start_key = start_date.strftime('%Y-%m-%d')
            end_key = end_date.strftime('%Y-%m-%d') + '\uffff'
            
            query_params = {
                'IndexName': 'GSI1',
                'KeyConditionExpression': 'gsi1pk = :pk AND gsi1sk BETWEEN :start AND :end',
                'ExpressionAttributeValues': {
                    ':pk': 'MEETINGS',
                    ':start': start_key,
                    ':end': end_key
                }
            }
            
            while True:
                response = self.table.query(**query_params)
                meetings.extend(response.get('Items', []))
                if 'LastEvaluatedKey' not in response:
                    break
                query_params['ExclusiveStartKey'] = response['LastEvaluatedKey']
            
            return meetings
            
        except ClientError as e:
            logger.error(f"Error querying meetings by date: {str(e)}")
            return []


BEDROCK_MODEL_ID = os.environ.get('BEDROCK_MODEL_ID', 'anthropic.claude-sonnet-5-5')
LLM_MAX_TOKENS = int(os.environ.get('LLM_MAX_TOKENS', '4096'))


class ExtractedActionItem(BaseModel):
    """Pydantic model for extracted action item from LLM."""
    model_config = ConfigDict(extra='ignore')
    description: str
    assignee: str
    due_date: Optional[str] = None
    timestamp: str
    context: str


class ExtractedDecision(BaseModel):
    """Pydantic model for extracted decision from LLM."""
    model_config = ConfigDict(extra='ignore')
    description: str
    decision_maker: str
    timestamp: str
    context: str
    impact: str


class ExtractionResult(BaseModel):
    """Pydantic model for the full extraction result from LLM."""
    model_config = ConfigDict(extra='ignore')
    summary: str
    topics: List[str]
    action_items: List[ExtractedActionItem] = []
    decisions: List[ExtractedDecision] = []


def _extract_json(text: str) -> ExtractionResult:
    """Extract and validate JSON from LLM response using Pydantic models."""
    # Try to parse the entire text as JSON first
    try:
        data = json.loads(text)
    except json.JSONDecodeError:
        # If that fails, try to extract the JSON substring
        start = text.find('{')
        end = text.rfind('}')
        if start == -1 or end == -1:
            raise ValueError("Model response did not contain JSON")
        try:
            data = json.loads(text[start:end+1])
        except json.JSONDecodeError as e:
            raise ValueError(f"Failed to parse JSON from model response: {e}")
    
    # Validate with Pydantic model
    return ExtractionResult(**data)


def _parse_timestamp(value: Any) -> float:
    """Convert 'HH:MM:SS' / 'MM:SS' / seconds into seconds from meeting start."""
    if isinstance(value, (int, float)):
        return float(value)
    try:
        parts = [float(p) for p in str(value).split(':')]
    except ValueError:
        return 0.0
    seconds = 0.0
    for p in parts:
        seconds = seconds * 60 + p
    return seconds


class ClaudeClient:
    """Thin wrapper over the Anthropic SDK's Bedrock (Mantle) client."""

    def __init__(self, region: str, model_id: str = BEDROCK_MODEL_ID,
                 max_tokens: int = LLM_MAX_TOKENS, client: Any = None):
        self.region = region
        self.model_id = model_id
        self.max_tokens = max_tokens
        self._client = client

    @property
    def client(self):
        if self._client is None:
            from anthropic import AnthropicBedrockMantle
            self._client = AnthropicBedrockMantle(aws_region=self.region)
        return self._client

    @retry_with_backoff(
        max_attempts=3, 
        base_delay=2.0, 
        max_delay=30.0,
        retryable_exceptions=(Exception,)  # Catch all for Bedrock since it wraps various errors
    )
    def complete(self, system: str, user: str, effort: str = 'medium') -> str:
        response = self.client.messages.create(
            model=self.model_id,
            max_tokens=self.max_tokens,
            system=system,
            output_config={'effort': effort},
            messages=[{'role': 'user', 'content': user}],
        )
        if response.stop_reason == 'refusal':
            raise RuntimeError("Claude declined this request")
        return ''.join(b.text for b in response.content if b.type == 'text')


EXTRACTION_SYSTEM_PROMPT = """You read meeting transcripts and pull out what people will need later.
Return JSON only:
{"summary": "3-5 sentences", "topics": ["..."],
 "action_items": [{"description": "...", "assignee": "name or Unassigned", "due_date": "YYYY-MM-DD or null",
                   "timestamp": "HH:MM:SS where it was agreed", "context": "short quote"}],
 "decisions": [{"description": "...", "decision_maker": "name or Group", "timestamp": "HH:MM:SS",
                "context": "short quote", "impact": "low|medium|high"}]}
Only include action items and decisions that were actually agreed in the meeting."""

ANSWER_SYSTEM_PROMPT = """You answer questions about past meetings using only the transcript excerpts given.
Each excerpt is tagged with its source number. Cite sources inline like [1]. If the excerpts do not
contain the answer, say so plainly. Finish with a line 'CONFIDENCE: <0.0-1.0>'."""


class TranscriptProcessor:
    """Processes meeting transcripts and extracts structured information."""

    def __init__(self, config: AWSConfig, claude: Optional[ClaudeClient] = None):
        """Initialize transcript processor."""
        self.config = config
        self.claude = claude or ClaudeClient(config.region)
        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=1000,
            chunk_overlap=150,
        )

    def chunk_transcript(self, segments: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """Split speaker segments into search chunks, keeping speaker and timestamp."""
        chunks = []
        for seg in segments:
            text = str(seg.get('text', '')).strip()
            if not text:
                continue
            for piece in self.text_splitter.split_text(text):
                chunks.append({
                    'text': f"{seg.get('speaker', 'Unknown')}: {piece}",
                    'speaker': seg.get('speaker', 'Unknown'),
                    'timestamp': _parse_timestamp(seg.get('timestamp', 0)),
                })
        return chunks

    @staticmethod
    def render_transcript(segments: List[Dict[str, Any]]) -> str:
        return '\n'.join(f"[{s.get('timestamp', '')}] {s.get('speaker', 'Unknown')}: {s.get('text', '')}"
                         for s in segments)

    def extract_insights(self, meeting_id: str, segments: List[Dict[str, Any]]
                         ) -> Tuple[Dict[str, Any], List[ActionItem], List[Decision]]:
        raw = self.claude.complete(EXTRACTION_SYSTEM_PROMPT,
                                   f"<transcript>\n{self.render_transcript(segments)}\n</transcript>")
        data = _extract_json(raw)
        actions = []
        for a in data.action_items:
            due = None
            if a.due_date:
                try:
                    due = datetime.fromisoformat(str(a.due_date))
                except ValueError:
                    due = None
            actions.append(ActionItem(
                action_id=str(uuid.uuid4()), meeting_id=meeting_id,
                description=a.description, assignee=a.assignee or 'Unassigned',
                due_date=due, status='open', timestamp=_parse_timestamp(a.timestamp),
                context=a.context))
        decisions = [Decision(
            decision_id=str(uuid.uuid4()), meeting_id=meeting_id,
            description=d.description, decision_maker=d.decision_maker or 'Group',
            timestamp=_parse_timestamp(d.timestamp), context=d.context,
            impact=d.impact) for d in data.decisions]
        return {'summary': data.summary, 'topics': data.topics}, actions, decisions

    def answer(self, question: str, documents: List[Document]) -> Dict[str, Any]:
        excerpts = '\n\n'.join(
            f"[{i + 1}] ({d.metadata.get('meeting_title', '')}, {d.metadata.get('meeting_date', '')[:10]}, "
            f"t={d.metadata.get('timestamp', 0)}s)\n{d.page_content}" for i, d in enumerate(documents))
        raw = self.claude.complete(ANSWER_SYSTEM_PROMPT,
                                   f"<excerpts>\n{excerpts}\n</excerpts>\n\nQuestion: {question}")
        confidence = 0.0
        match = re.search(r'CONFIDENCE:\s*([01](?:\.\d+)?)', raw)
        if match:
            confidence = float(match.group(1))
            raw = raw[:match.start()].rstrip()
        return {'answer': raw, 'confidence': confidence}


class MeetingNavigator:
    """Ties together ingestion (S3 -> extraction -> DynamoDB/OpenSearch) and question answering."""

    def __init__(self, config: Optional[AWSConfig] = None, search: Optional[OpenSearchManager] = None,
                 db: Optional[DynamoDBManager] = None, processor: Optional[TranscriptProcessor] = None):
        self.config = config or AWSConfig()
        self.search = search or OpenSearchManager(self.config)
        self.db = db or DynamoDBManager(self.config)
        self.processor = processor or TranscriptProcessor(self.config)

    @retry_with_backoff(max_attempts=3, base_delay=1.0, max_delay=15.0)
    def ingest(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        segments = payload.get('transcript') or []
        if not segments:
            raise ValueError("transcript must contain at least one segment")
        meeting_id = payload.get('meeting_id') or str(uuid.uuid4())
        meeting_type_str = payload.get('meeting_type', 'other')
        try:
            meeting_type = MeetingType(meeting_type_str)
        except ValueError:
            logger.warning(f"Invalid meeting_type '{meeting_type_str}' provided, defaulting to OTHER")
            meeting_type = MeetingType.OTHER
        date = datetime.fromisoformat(str(payload.get('date', datetime.utcnow().isoformat())).replace('Z', '+00:00'))
        metadata = MeetingMetadata(
            meeting_id=meeting_id, title=payload.get('title', 'Untitled meeting'), date=date,
            duration_minutes=int(payload.get('duration_minutes', 0)),
            participants=list(payload.get('participants', [])), meeting_type=meeting_type,
            organizer=payload.get('organizer', ''), tags=list(payload.get('tags', [])))

        if self.config.s3_bucket:
            self._upload_to_s3(meeting_id, payload)
        insights, actions, decisions = self.processor.extract_insights(meeting_id, segments)
        self.db.store_meeting_metadata(metadata)
        if actions:
            self.db.store_action_items(actions)
        if decisions:
            self.db.store_decisions(decisions)
        self.search.create_index_if_not_exists()
        self.search.index_transcript(meeting_id, self.processor.render_transcript(segments), metadata,
                                     self.processor.chunk_transcript(segments))
        return {'meeting_id': meeting_id, **insights,
                'action_items': [asdict(a) | {'due_date': a.due_date.isoformat() if a.due_date else None}
                                 for a in actions],
                'decisions': [asdict(d) for d in decisions]}

    @retry_with_backoff(max_attempts=3, base_delay=1.0, max_delay=10.0)
    def _upload_to_s3(self, meeting_id: str, payload: Dict[str, Any]):
        """Upload transcript to S3 with retry logic."""
        self.config.s3_client.put_object(
            Bucket=self.config.s3_bucket, Key=f"transcripts/{meeting_id}.json",
            Body=json.dumps(payload).encode(), ServerSideEncryption='AES256')
        logger.info(f"Uploaded transcript to S3: {meeting_id}")

    def query(self, question: str, max_results: int = 5,
              filters: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        docs = self.search.search(question, filters=filters, k=max_results)
        if not docs:
            return {'query': question, 'answer': "I couldn't find anything about that in the indexed meetings.",
                    'sources': [], 'confidence': 0.0}
        result = self.processor.answer(question, docs)
        sources = [{'meeting_id': d.metadata.get('meeting_id'), 'meeting_title': d.metadata.get('meeting_title'),
                    'date': str(d.metadata.get('meeting_date', ''))[:10], 'timestamp': d.metadata.get('timestamp'),
                    'speaker': d.metadata.get('speaker'), 'excerpt': d.page_content[:200]} for d in docs]
        return {'query': question, 'answer': result['answer'], 'sources': sources,
                'confidence': result['confidence']}


# ==================== REST API ====================
class DateRange(BaseModel):
    start: str
    end: str


class QueryRequest(BaseModel):
    query: str = Field(..., min_length=3, max_length=2000)
    max_results: int = Field(5, ge=1, le=20)
    date_range: Optional[DateRange] = None
    participants: Optional[List[str]] = None
    meeting_type: Optional[str] = None


app = FastAPI(title="Meeting Context Navigator", version="1.0.0")
_navigator: Optional[MeetingNavigator] = None
API_KEY = os.environ.get('API_KEY')

if not API_KEY:
    raise ValueError("API_KEY environment variable must be set")


def get_navigator() -> MeetingNavigator:
    global _navigator
    if _navigator is None:
        _navigator = MeetingNavigator()
    return _navigator


def _check_key(x_api_key: Optional[str]):
    if not API_KEY:
        raise HTTPException(status_code=500, detail="API key not configured")
    if not x_api_key or not secrets.compare_digest(x_api_key, API_KEY):
        raise HTTPException(status_code=401, detail="Invalid API key")


@app.middleware("http")
async def correlation_id_middleware(request: Request, call_next):
    """Middleware to generate and propagate correlation IDs for request tracing."""
    # Extract or generate correlation ID
    correlation_id = request.headers.get('X-Correlation-ID') or str(uuid.uuid4())
    
    # Set correlation ID in context variable for logging
    token = correlation_id_var.set(correlation_id)
    
    # Add to request state for access in route handlers
    request.state.correlation_id = correlation_id
    
    start_time = time.time()
    
    try:
        response = await call_next(request)
        # Add correlation ID to response headers
        response.headers['X-Correlation-ID'] = correlation_id
        # Log request completion
        duration_ms = (time.time() - start_time) * 1000
        logger.info(
            "Request completed",
            extra={
                'method': request.method,
                'path': request.url.path,
                'status_code': response.status_code,
                'duration_ms': round(duration_ms, 2),
            }
        )
        return response
    except Exception as e:
        duration_ms = (time.time() - start_time) * 1000
        logger.error(
            "Request failed",
            extra={
                'method': request.method,
                'path': request.url.path,
                'duration_ms': round(duration_ms, 2),
                'error': str(e),
            }
        )
        raise
    finally:
        correlation_id_var.reset(token)


@app.get('/health')
def health():
    return {'status': 'healthy', 'model': BEDROCK_MODEL_ID}


@app.post('/meetings', status_code=201)
def ingest_meeting(payload: Dict[str, Any], x_api_key: Optional[str] = Header(None)):
    _check_key(x_api_key)
    try:
        return get_navigator().ingest(payload)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except ClientError as e:
        error_code = e.response.get('Error', {}).get('Code', 'Unknown')
        logger.error(f"AWS error during ingestion: {error_code} - {e}")
        raise HTTPException(status_code=502, detail=f"AWS service error: {error_code}")
    except Exception as e:
        logger.error(f"Unexpected error during ingestion: {e}")
        raise HTTPException(status_code=500, detail="Internal server error")


@app.post('/query')
def query_meetings(body: QueryRequest, x_api_key: Optional[str] = Header(None)):
    _check_key(x_api_key)
    filters: Dict[str, Any] = {}
    if body.date_range:
        filters['date_range'] = body.date_range.model_dump()
    if body.participants:
        filters['participants'] = body.participants
    if body.meeting_type:
        filters['meeting_type'] = body.meeting_type
    try:
        return get_navigator().query(body.query, body.max_results, filters or None)
    except Exception as e:
        logger.error(f"Error during query: {e}")
        raise HTTPException(status_code=500, detail="Query processing failed")


@app.get('/meetings/{meeting_id}')
def meeting_details(meeting_id: str, x_api_key: Optional[str] = Header(None)):
    _check_key(x_api_key)
    try:
        item = get_navigator().db.get_meeting_metadata(meeting_id)
        if not item:
            raise HTTPException(status_code=404, detail="Meeting not found")
        return json.loads(json.dumps(item, default=str))
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error retrieving meeting {meeting_id}: {e}")
        raise HTTPException(status_code=500, detail="Failed to retrieve meeting")


@app.get('/action-items')
def action_items(assignee: str, x_api_key: Optional[str] = Header(None)):
    _check_key(x_api_key)
    try:
        items = get_navigator().db.query_action_items_by_assignee(assignee)
        return json.loads(json.dumps(items, default=str))
    except Exception as e:
        logger.error(f"Error querying action items for {assignee}: {e}")
        raise HTTPException(status_code=500, detail="Failed to query action items")


def run_streamlit_ui():
    """Chat UI: `streamlit run app.py`."""
    import streamlit as st

    st.set_page_config(page_title="Meeting Context Navigator", page_icon="🗂️")
    st.title("Meeting Context Navigator")
    navigator = st.cache_resource(MeetingNavigator)()

    with st.sidebar:
        st.header("Upload transcript")
        uploaded = st.file_uploader("Transcript JSON", type=['json'])
        if uploaded and st.button("Process"):
            with st.spinner("Extracting action items and decisions..."):
                result = navigator.ingest(json.load(uploaded))
            st.success(f"Indexed meeting {result['meeting_id']}")
            st.json(result)

    if 'history' not in st.session_state:
        st.session_state.history = []
    for role, text in st.session_state.history:
        st.chat_message(role).write(text)
    question = st.chat_input("Ask about your meetings")
    if question:
        st.chat_message('user').write(question)
        result = navigator.query(question)
        st.chat_message('assistant').write(result['answer'])
        with st.expander("Sources"):
            st.json(result['sources'])
        st.session_state.history += [('user', question), ('assistant', result['answer'])]


def _running_in_streamlit() -> bool:
    try:
        from streamlit.runtime.scriptrunner import get_script_run_ctx
        return get_script_run_ctx(suppress_warning=True) is not None
    except Exception:
        return False


if _running_in_streamlit():
    run_streamlit_ui()
elif __name__ == '__main__':
    import uvicorn
    uvicorn.run(app, host=os.environ.get('HOST', '0.0.0.0'), port=int(os.environ.get('PORT', '8000')))
