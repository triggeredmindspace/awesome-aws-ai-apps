import asyncio
import base64
import hashlib
import hmac
import json
import logging
import os
import re
import time
import unicodedata
import heapq
from datetime import datetime, timedelta
from enum import Enum
from typing import Any, Dict, List, Optional, Set, Tuple
from uuid import uuid4
from concurrent.futures import ThreadPoolExecutor
from collections import OrderedDict, defaultdict
from contextlib import asynccontextmanager

import boto3
from botocore.config import Config
from botocore.exceptions import ClientError, NoCredentialsError, PartialCredentialsError, BotoCoreError
from fastapi import FastAPI, HTTPException, WebSocket, WebSocketDisconnect, BackgroundTasks, Security, Depends, Request, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from fastapi.security import APIKeyHeader
from pydantic import BaseModel, Field, validator
import uvicorn
import bleach
from PIL import Image
import io


# ==================== Structured Logging ====================
class CorrelationIdFilter(logging.Filter):
    """Add correlation ID to log records."""
    
    def filter(self, record: logging.LogRecord) -> bool:
        # Get correlation ID from context variable if available
        correlation_id = getattr(record, 'correlation_id', None)
        if correlation_id is None:
            # Try to get from contextvars (set by middleware)
            try:
                import contextvars
                correlation_id = _correlation_id_var.get()
            except (ImportError, LookupError):
                correlation_id = "-"
        record.correlation_id = correlation_id
        return True


class StructuredFormatter(logging.Formatter):
    """JSON formatter for structured logging."""
    
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.default_fields = {
            "service": "livestream-sentiment",
            "version": "1.0.0",
        }
    
    def format(self, record: logging.LogRecord) -> str:
        log_data = {
            "timestamp": datetime.utcnow().isoformat() + "Z",
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
            "correlation_id": getattr(record, 'correlation_id', '-'),
            **self.default_fields,
        }
        
        # Add extra fields from record
        for key, value in record.__dict__.items():
            if key not in {
                'name', 'msg', 'args', 'created', 'filename', 'funcName',
                'levelname', 'levelno', 'lineno', 'module', 'msecs',
                'message', 'pathname', 'process', 'processName', 'relativeCreated',
                'thread', 'threadName', 'exc_info', 'exc_text', 'stack_info',
                'correlation_id'
            }:
                # Convert non-serializable values
                try:
                    json.dumps(value)
                    log_data[key] = value
                except (TypeError, ValueError):
                    log_data[key] = str(value)
        
        # Add exception info if present
        if record.exc_info:
            log_data["exception"] = self.formatException(record.exc_info)
        
        return json.dumps(log_data, ensure_ascii=False)


# Context variable for correlation ID
try:
    import contextvars
    _correlation_id_var: contextvars.ContextVar[str] = contextvars.ContextVar('correlation_id', default='-')
except ImportError:
    _correlation_id_var = None


def setup_logging():
    """Configure structured logging based on environment."""
    log_level = os.getenv('LOG_LEVEL', 'INFO').upper()
    log_format = os.getenv('LOG_FORMAT', 'json').lower()  # 'json' or 'text'
    
    root_logger = logging.getLogger()
    root_logger.setLevel(log_level)
    
    # Clear existing handlers
    for handler in root_logger.handlers[:]:
        root_logger.removeHandler(handler)
    
    handler = logging.StreamHandler()
    handler.addFilter(CorrelationIdFilter())
    
    if log_format == 'json':
        handler.setFormatter(StructuredFormatter())
    else:
        handler.setFormatter(logging.Formatter(
            '%(asctime)s - %(name)s - %(levelname)s - [%(correlation_id)s] - %(message)s'
        ))
    
    root_logger.addHandler(handler)
    
    # Reduce noise from third-party loggers
    logging.getLogger('botocore').setLevel(logging.WARNING)
    logging.getLogger('boto3').setLevel(logging.WARNING)
    logging.getLogger('urllib3').setLevel(logging.WARNING)
    logging.getLogger('anthropic').setLevel(logging.WARNING)


# Initialize logging
setup_logging()
logger = logging.getLogger(__name__)


# ==================== Rate Limiter ====================
class RateLimiter:
    """
    Sliding window rate limiter with per-key tracking.
    Thread-safe for async usage with asyncio locks.
    Uses a background task and a min-heap for efficient expired key cleanup.
    """
    
    def __init__(self, max_requests: int, window_seconds: int):
        self.max_requests = max_requests
        self.window_seconds = window_seconds
        self._requests: Dict[str, List[float]] = defaultdict(list)
        self._locks: Dict[str, asyncio.Lock] = defaultdict(asyncio.Lock)
        self._cleanup_interval = 60  # seconds
        
        # Heap of (expiration_time, key) for efficient cleanup
        self._expiration_heap: List[Tuple[float, str]] = []
        # Current expiration time for each key (to handle stale heap entries)
        self._current_expiration: Dict[str, float] = {}
        self._heap_lock = asyncio.Lock()
        self._cleanup_task: Optional[asyncio.Task] = None
    
    def start_cleanup_task(self):
        """Start the background cleanup task. Must be called when event loop is running."""
        if self._cleanup_task is None or self._cleanup_task.done():
            self._cleanup_task = asyncio.create_task(self._cleanup_loop())
    
    async def stop_cleanup_task(self):
        """Stop the background cleanup task."""
        if self._cleanup_task and not self._cleanup_task.done():
            self._cleanup_task.cancel()
            try:
                await self._cleanup_task
            except asyncio.CancelledError:
                pass
    
    async def _cleanup_loop(self):
        """Background task that periodically removes expired keys."""
        try:
            while True:
                await asyncio.sleep(self._cleanup_interval)
                await self._cleanup_expired()
        except asyncio.CancelledError:
            logger.debug("RateLimiter cleanup task cancelled")
            raise
        except Exception as e:
            logger.error("RateLimiter cleanup task error", extra={"error": str(e)})
    
    async def _cleanup_expired(self):
        """Remove keys that have expired based on the heap."""
        now = time.time()
        async with self._heap_lock:
            while self._expiration_heap and self._expiration_heap[0][0] <= now:
                exp_time, key = heapq.heappop(self._expiration_heap)
                # Check if this heap entry is stale (key has been updated with a later expiration)
                if self._current_expiration.get(key) != exp_time:
                    continue
                # Key is expired, remove it
                async with self._locks[key]:
                    # Double-check expiration while holding the lock
                    if self._current_expiration.get(key) == exp_time:
                        self._requests.pop(key, None)
                        self._locks.pop(key, None)
                        self._current_expiration.pop(key, None)
    
    async def acquire(self, key: str, cost: int = 1) -> Tuple[bool, Dict[str, Any]]:
        """
        Attempt to acquire rate limit tokens.
        
        Args:
            key: Rate limit key (e.g., API key, IP, stream_id)
            cost: Number of tokens to consume
            
        Returns:
            Tuple of (allowed: bool, metadata: dict with limit, remaining, reset_time)
        """
        now = time.time()
        
        async with self._locks[key]:
            # Remove expired entries for this key
            cutoff = now - self.window_seconds
            self._requests[key] = [ts for ts in self._requests[key] if ts > cutoff]
            
            current_count = len(self._requests[key])
            remaining = max(0, self.max_requests - current_count - cost + 1)
            allowed = current_count + cost <= self.max_requests
            
            if allowed:
                # Add timestamps for each token consumed
                self._requests[key].extend([now] * cost)
            
            # Calculate reset time (when oldest request expires)
            reset_time = int(now + self.window_seconds)
            if self._requests[key]:
                oldest = min(self._requests[key])
                reset_time = int(oldest + self.window_seconds)
            
            # Update expiration heap
            if self._requests[key]:
                latest = max(self._requests[key])
                new_exp = latest + self.window_seconds
            else:
                # No requests, expire immediately (will be cleaned up)
                new_exp = now
            
            async with self._heap_lock:
                self._current_expiration[key] = new_exp
                heapq.heappush(self._expiration_heap, (new_exp, key))
            
            metadata = {
                "limit": self.max_requests,
                "remaining": remaining if allowed else 0,
                "reset": reset_time,
                "retry_after": 0 if allowed else max(1, int(reset_time - now))
            }
            
            return allowed, metadata
    
    def get_headers(self, metadata: Dict[str, Any]) -> Dict[str, str]:
        """Generate rate limit headers for HTTP responses."""
        return {
            "X-RateLimit-Limit": str(metadata["limit"]),
            "X-RateLimit-Remaining": str(metadata["remaining"]),
            "X-RateLimit-Reset": str(metadata["reset"]),
        }


# ==================== AWS Configuration and Validation ====================
class AWSClientManager:
    """Manages AWS client configuration with proper credential validation, retries, and error handling."""
    
    # Boto3 client configuration with retries and timeouts
    BOTO3_CONFIG = Config(
        retries={
            'max_attempts': 5,
            'mode': 'adaptive'  # Uses exponential backoff
        },
        connect_timeout=5,
        read_timeout=60,
        max_pool_connections=50
    )
    
    _clients = {}
    _credentials_validated = False
    
    @classmethod
    def validate_credentials(cls) -> bool:
        """
        Validate AWS credentials on startup.
        
        Returns:
            bool: True if credentials are valid
            
        Raises:
            NoCredentialsError: If no credentials are found
            PartialCredentialsError: If credentials are incomplete
            ClientError: If credentials are invalid
        """
        if cls._credentials_validated:
            return True
        
        try:
            # Use STS to validate credentials
            sts_client = boto3.client('sts', config=cls.BOTO3_CONFIG)
            response = sts_client.get_caller_identity()
            
            logger.info("AWS credentials validated successfully", extra={"account": response.get('Account', 'Unknown')})
            cls._credentials_validated = True
            return True
            
        except NoCredentialsError as e:
            logger.error("AWS credentials not found. Please configure credentials.")
            raise
        except PartialCredentialsError as e:
            logger.error("AWS credentials are incomplete.")
            raise
        except ClientError as e:
            logger.error("AWS credentials validation failed", extra={"error": str(e)})
            raise
        except Exception as e:
            logger.error("Unexpected error during AWS credential validation", extra={"error": str(e)})
            raise
    
    @classmethod
    def get_client(cls, service_name: str, region_name: Optional[str] = None):
        """
        Get or create a boto3 client with proper configuration.
        
        Args:
            service_name: AWS service name (e.g., 's3', 'dynamodb')
            region_name: AWS region name (optional)
            
        Returns:
            Configured boto3 client
        """
        # Validate credentials first
        if not cls._credentials_validated:
            cls.validate_credentials()
        
        # Create cache key
        cache_key = f"{service_name}:{region_name or 'default'}"
        
        # Return cached client if available
        if cache_key in cls._clients:
            return cls._clients[cache_key]
        
        # Create new client with configuration
        try:
            client_kwargs = {'config': cls.BOTO3_CONFIG}
            if region_name:
                client_kwargs['region_name'] = region_name
            
            client = boto3.client(service_name, **client_kwargs)
            cls._clients[cache_key] = client
            
            logger.info("Created AWS client", extra={"service": service_name, "region": region_name or 'default'})
            return client
            
        except Exception as e:
            logger.error("Failed to create AWS client", extra={"service": service_name, "error": str(e)})
            raise
    
    @classmethod
    async def execute_with_backoff(cls, func, *args, max_retries: int = 5, **kwargs):
        """
        Execute AWS API call with exponential backoff.
        
        Args:
            func: Function to execute
            *args: Positional arguments for the function
            max_retries: Maximum number of retry attempts
            **kwargs: Keyword arguments for the function
            
        Returns:
            Result of the function call
            
        Raises:
            Exception: If all retries are exhausted
        """
        base_delay = 1  # Start with 1 second
        max_delay = 60  # Cap at 60 seconds
        
        for attempt in range(max_retries):
            try:
                # Execute in thread pool for sync boto3 calls
                loop = asyncio.get_event_loop()
                result = await loop.run_in_executor(None, lambda: func(*args, **kwargs))
                return result
                
            except ClientError as e:
                error_code = e.response.get('Error', {}).get('Code', '')
                
                # Don't retry on certain errors
                non_retryable_errors = [
                    'AccessDenied',
                    'InvalidAccessKeyId',
                    'SignatureDoesNotMatch',
                    'InvalidClientTokenId'
                ]
                
                if error_code in non_retryable_errors:
                    logger.error("Non-retryable AWS error", extra={"error_code": error_code})
                    raise
                
                # Retry on throttling and server errors
                if attempt < max_retries - 1:
                    # Calculate exponential backoff with jitter
                    delay = min(base_delay * (2 ** attempt), max_delay)
                    jitter = delay * 0.1 * (0.5 - asyncio.get_event_loop().time() % 1)
                    total_delay = delay + jitter
                    
                    logger.warning("AWS API call failed, retrying", extra={
                        "attempt": attempt + 1,
                        "max_retries": max_retries,
                        "error_code": error_code,
                        "delay_seconds": round(total_delay, 2)
                    })
                    await asyncio.sleep(total_delay)
                else:
                    logger.error("AWS API call failed after max retries", extra={
                        "max_retries": max_retries,
                        "error_code": error_code
                    })
                    raise
                    
            except BotoCoreError as e:
                if attempt < max_retries - 1:
                    delay = min(base_delay * (2 ** attempt), max_delay)
                    logger.warning("BotoCore error, retrying", extra={
                        "attempt": attempt + 1,
                        "max_retries": max_retries,
                        "error": str(e),
                        "delay_seconds": delay
                    })
                    await asyncio.sleep(delay)
                else:
                    logger.error("BotoCore error after max retries", extra={
                        "max_retries": max_retries,
                        "error": str(e)
                    })
                    raise
                    
            except Exception as e:
                logger.error("Unexpected error during AWS API call", extra={"error": str(e)})
                raise


# ==================== Input Validation Framework ====================
class InputValidator:
    """Centralized input validation and sanitization framework.
    
    Note: Regex-based injection detection is a secondary defense-in-depth measure.
    Primary defenses: parameterized queries for SQL, proper escaping for shell commands,
    and context-aware output encoding for XSS.
    SQL injection detection has been removed as the application uses DynamoDB (NoSQL)
    which is not vulnerable to SQL injection.
    """
    
    # Allowed HTML tags and attributes for sanitization
    ALLOWED_TAGS = ['p', 'br', 'strong', 'em', 'u', 'a', 'ul', 'ol', 'li']
    ALLOWED_ATTRIBUTES = {'a': ['href', 'title']}
    ALLOWED_PROTOCOLS = ['http', 'https']
    
    # Validation patterns
    EMAIL_PATTERN = re.compile(r'^[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}$')
    ALPHANUMERIC_PATTERN = re.compile(r'^[a-zA-Z0-9_-]+$')
    UUID_PATTERN = re.compile(r'^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$', re.IGNORECASE)
    
    # Dangerous patterns (improved for defense-in-depth)
    XSS_PATTERNS = [
        re.compile(r'<script[^>]*>.*?</script>', re.IGNORECASE | re.DOTALL),
        re.compile(r'javascript:', re.IGNORECASE),
        re.compile(r'vbscript:', re.IGNORECASE),
        re.compile(r'data:', re.IGNORECASE),
        re.compile(r'on\w+\s*=', re.IGNORECASE),
        re.compile(r'<iframe[^>]*>', re.IGNORECASE),
        re.compile(r'<object[^>]*>', re.IGNORECASE),
        re.compile(r'<embed[^>]*>', re.IGNORECASE),
        re.compile(r'<link[^>]*>', re.IGNORECASE),
        re.compile(r'<meta[^>]*>', re.IGNORECASE),
        re.compile(r'<style[^>]*>.*?</style>', re.IGNORECASE | re.DOTALL),
        re.compile(r'expression\s*\(', re.IGNORECASE),
    ]
    
    COMMAND_INJECTION_PATTERNS = [
        re.compile(r'[;&|`$]'),
        re.compile(r'\$\(.*?\)'),
        re.compile(r'`.*?`'),
        re.compile(r'\|\|'),
        re.compile(r'&&'),
        re.compile(r'\n'),
        re.compile(r'\r'),
        re.compile(r'\$\{.*?\}'),
    ]
    
    @classmethod
    def sanitize_html(cls, text: str) -> str:
        """Sanitize HTML content using bleach library."""
        if not text:
            return ""
        
        return bleach.clean(
            text,
            tags=cls.ALLOWED_TAGS,
            attributes=cls.ALLOWED_ATTRIBUTES,
            protocols=cls.ALLOWED_PROTOCOLS,
            strip=True
        )
    
    @classmethod
    def validate_string(cls, value: str, field_name: str, max_length: int = None, 
                       min_length: int = 0, pattern: re.Pattern = None,
                       allow_empty: bool = False) -> str:
        """
        Validate and sanitize string input.
        
        Args:
            value: Input string to validate
            field_name: Name of the field for error messages
            max_length: Maximum allowed length
            min_length: Minimum required length
            pattern: Regex pattern to match
            allow_empty: Whether empty strings are allowed
            
        Returns:
            Validated and sanitized string
            
        Raises:
            ValueError: If validation fails
        """
        if value is None:
            if allow_empty:
                return ""
            raise ValueError(f"{field_name} cannot be None")
        
        # Convert to string and normalize
        value = str(value).strip()
        
        # Check empty
        if not value and not allow_empty:
            raise ValueError(f"{field_name} cannot be empty")
        
        # Check length
        if min_length and len(value) < min_length:
            raise ValueError(f"{field_name} must be at least {min_length} characters")
        
        if max_length and len(value) > max_length:
            raise ValueError(f"{field_name} exceeds maximum length of {max_length}")
        
        # Check pattern
        if pattern and not pattern.match(value):
            raise ValueError(f"{field_name} format is invalid")
        
        # Check for injection attacks
        cls.check_injection_attacks(value, field_name)
        
        return value
    
    @classmethod
    def check_injection_attacks(cls, value: str, field_name: str):
        """
        Check for common injection attack patterns.
        
        Args:
            value: Input to check
            field_name: Field name for error messages
            
        Raises:
            ValueError: If injection pattern detected
        """
        # XSS
        for pattern in cls.XSS_PATTERNS:
            if pattern.search(value):
                logger.warning("XSS pattern detected", extra={"field": field_name})
                raise ValueError(f"{field_name} contains potentially malicious script patterns")
        
        # Command Injection
        for pattern in cls.COMMAND_INJECTION_PATTERNS:
            if pattern.search(value):
                logger.warning("Command injection pattern detected", extra={"field": field_name})
                raise ValueError(f"{field_name} contains potentially malicious command patterns")
    
    @classmethod
    def validate_integer(cls, value: Any, field_name: str, min_value: int = None, 
                        max_value: int = None) -> int:
        """
        Validate integer input.
        
        Args:
            value: Input to validate
            field_name: Field name for error messages
            min_value: Minimum allowed value
            max_value: Maximum allowed value
            
        Returns:
            Validated integer
            
        Raises:
            ValueError: If validation fails
        """
        try:
            int_value = int(value)
        except (TypeError, ValueError):
            raise ValueError(f"{field_name} must be a valid integer")
        
        if min_value is not None and int_value < min_value:
            raise ValueError(f"{field_name} must be at least {min_value}")
        
        if max_value is not None and int_value > max_value:
            raise ValueError(f"{field_name} must be at most {max_value}")
        
        return int_value
    
    @classmethod
    def validate_float(cls, value: Any, field_name: str, min_value: float = None, 
                      max_value: float = None) -> float:
        """
        Validate float input.
        
        Args:
            value: Input to validate
            field_name: Field name for error messages
            min_value: Minimum allowed value
            max_value: Maximum allowed value
            
        Returns:
            Validated float
            
        Raises:
            ValueError: If validation fails
        """
        try:
            float_value = float(value)
        except (TypeError, ValueError):
            raise ValueError(f"{field_name} must be a valid number")
        
        if min_value is not None and float_value < min_value:
            raise ValueError(f"{field_name} must be at least {min_value}")
        
        if max_value is not None and float_value > max_value:
            raise ValueError(f"{field_name} must be at most {max_value}")
        
        return float_value
    
    @classmethod
    def validate_email(cls, email: str) -> str:
        """
        Validate email address format.
        
        Args:
            email: Email address to validate
            
        Returns:
            Validated email
            
        Raises:
            ValueError: If email format is invalid
        """
        email = cls.validate_string(email, "email", max_length=254)
        
        if not cls.EMAIL_PATTERN.match(email):
            raise ValueError("Invalid email format")
        
        return email.lower()
    
    @classmethod
    def validate_uuid(cls, uuid_str: str, field_name: str = "UUID") -> str:
        """
        Validate UUID format.
        
        Args:
            uuid_str: UUID string to validate
            field_name: Field name for error messages
            
        Returns:
            Validated UUID string
            
        Raises:
            ValueError: If UUID format is invalid
        """
        uuid_str = cls.validate_string(uuid_str, field_name, max_length=36)
        
        if not cls.UUID_PATTERN.match(uuid_str):
            raise ValueError(f"{field_name} must be a valid UUID")
        
        return uuid_str.lower()
    

    @classmethod
    def validate_dict(cls, data: Any, field_name: str, required_keys: List[str] = None,
                      max_keys: int = 100) -> Dict:
        """Validate that data is a dict with the required keys and a bounded size."""
        if not isinstance(data, dict):
            raise ValueError(f"{field_name} must be an object")
        if len(data) > max_keys:
            raise ValueError(f"{field_name} has too many keys (max {max_keys})")
        missing = [k for k in (required_keys or []) if k not in data]
        if missing:
            raise ValueError(f"{field_name} is missing required keys: {', '.join(missing)}")
        return data

    @classmethod
    def sanitize_text(cls, text: str, max_length: int = 5000) -> str:
        """Normalize free text (comments, transcripts) without rejecting it outright."""
        if not text:
            return ""
        text = unicodedata.normalize("NFKC", str(text))
        text = "".join(ch for ch in text if ch.isprintable() or ch in "\n\t")
        return bleach.clean(text, tags=[], strip=True)[:max_length].strip()


# ==================== Configuration ====================
def _load_yaml_config() -> Dict[str, Any]:
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "config.yaml")
    try:
        import yaml
        with open(path) as fh:
            return yaml.safe_load(fh) or {}
    except Exception:  # config.yaml is optional
        return {}


_CONFIG = _load_yaml_config()
_LLM = _CONFIG.get("llm_config", {})

AWS_REGION = os.getenv("AWS_REGION", _CONFIG.get("aws_region", "us-east-1"))
BEDROCK_MODEL_ID = os.getenv("BEDROCK_MODEL_ID", _LLM.get("model", "anthropic.claude-sonnet-5-5"))
LLM_MAX_TOKENS = int(os.getenv("LLM_MAX_TOKENS", _LLM.get("max_tokens", 2048)))
STACK_NAME = os.getenv("STACK_NAME", "livestream-sentiment")
SENTIMENT_TABLE = os.getenv("DYNAMODB_TABLE_NAME", f"{STACK_NAME}-sentiment-analysis")
TRANSCRIPTIONS_TABLE = os.getenv("DYNAMODB_TRANSCRIPTIONS_TABLE", f"{STACK_NAME}-transcriptions")
REKOGNITION_TABLE = os.getenv("DYNAMODB_REKOGNITION_TABLE", f"{STACK_NAME}-rekognition-results")
KINESIS_DATA_STREAM = os.getenv("KINESIS_DATA_STREAM_NAME", "")
EVENT_BUS_NAME = os.getenv("EVENTBRIDGE_BUS_NAME", "default")
API_KEY = os.getenv("API_KEY", "")
ALERT_THRESHOLD = float(os.getenv("SENTIMENT_ALERT_THRESHOLD", "-0.5"))
ENABLE_AWS = os.getenv("ENABLE_AWS_PERSISTENCE", "true").lower() == "true"

# Rate limiting configuration
RATE_LIMIT_REQUESTS = int(os.getenv("RATE_LIMIT_REQUESTS", "100"))
RATE_LIMIT_WINDOW = int(os.getenv("RATE_LIMIT_WINDOW", "60"))  # seconds
RATE_LIMIT_ENABLED = os.getenv("RATE_LIMIT_ENABLED", "true").lower() == "true"

# Bedrock token-based rate limiting (replaces request-based)
BEDROCK_RATE_LIMIT_TOKENS = int(os.getenv("BEDROCK_RATE_LIMIT_TOKENS", "50000"))
BEDROCK_RATE_LIMIT_WINDOW = int(os.getenv("BEDROCK_RATE_LIMIT_WINDOW", "60"))

# Image upload limits
MAX_IMAGE_BASE64_LENGTH = int(os.getenv("MAX_IMAGE_BASE64_LENGTH", "15000000"))  # ~11MB decoded
MAX_IMAGE_DIMENSION = int(os.getenv("MAX_IMAGE_DIMENSION", "4096"))  # max width/height in pixels


# ==================== Rate Limiter Instances ====================
# Global rate limiter for API endpoints
api_rate_limiter = RateLimiter(RATE_LIMIT_REQUESTS, RATE_LIMIT_WINDOW)
# Token-based rate limiter for Bedrock calls (cost control)
bedrock_rate_limiter = RateLimiter(BEDROCK_RATE_LIMIT_TOKENS, BEDROCK_RATE_LIMIT_WINDOW)


# ==================== Claude on Bedrock ====================
class SentimentLabel(str, Enum):
    POSITIVE = "positive"
    NEUTRAL = "neutral"
    NEGATIVE = "negative"
    MIXED = "mixed"


SENTIMENT_SYSTEM_PROMPT = (
    "You analyze audience reactions during live streams. For each numbered message, return "
    "its sentiment label (positive, neutral, negative or mixed), a score from -1.0 (very "
    "negative) to 1.0 (very positive), the dominant emotion in one word, and up to three "
    "short topic keywords. Reply with JSON only, in the form "
    '{"results": [{"index": 0, "label": "...", "score": 0.0, "emotion": "...", "topics": []}], '
    '"summary": "one sentence on the overall mood"}.'
)


class ClaudeSentimentAnalyzer:
    """Scores batches of comments/transcript snippets with Claude via the Bedrock Mantle client."""

    def __init__(self, model_id: str = BEDROCK_MODEL_ID, region: str = AWS_REGION,
                 max_tokens: int = LLM_MAX_TOKENS, client: Any = None):
        self.model_id = model_id
        self.region = region
        self.max_tokens = max_tokens
        self._client = client

    @property
    def client(self):
        if self._client is None:
            from anthropic import AnthropicBedrockMantle
            self._client = AnthropicBedrockMantle(aws_region=self.region)
        return self._client

    @staticmethod
    def _extract_json(text: str) -> Dict[str, Any]:
        match = re.search(r"\{.*\}", text, re.DOTALL)
        if not match:
            raise ValueError("Model response did not contain JSON")
        return json.loads(match.group(0))

    @staticmethod
    def _extract_text_from_response(response) -> str:
        """Extract text content from Anthropic response, handling various response structures."""
        content = getattr(response, 'content', None)
        if content is None:
            raise ValueError("Response missing content attribute")
        
        # Handle string content (unlikely but possible in some versions/mocks)
        if isinstance(content, str):
            return content
        
        # Handle iterable content (list of ContentBlock objects)
        try:
            text_parts = []
            for block in content:
                # Get block type safely (handles both objects and dicts)
                block_type = getattr(block, 'type', None)
                if block_type is None and isinstance(block, dict):
                    block_type = block.get('type')
                
                if block_type == 'text':
                    # Get text content safely
                    block_text = getattr(block, 'text', None)
                    if block_text is None and isinstance(block, dict):
                        block_text = block.get('text')
                    if block_text:
                        text_parts.append(str(block_text))
            return "".join(text_parts)
        except TypeError:
            # content is not iterable
            raise ValueError("Response content is not iterable and not a string")

    def analyze(self, texts: List[str]) -> Dict[str, Any]:
        numbered = "\n".join(f"{i}. {t}" for i, t in enumerate(texts))
        response = self.client.messages.create(
            model=self.model_id,
            max_tokens=self.max_tokens,
            system=SENTIMENT_SYSTEM_PROMPT,
            output_config={"effort": "low"},
            messages=[{"role": "user", "content": f"<messages>\n{numbered}\n</messages>"}],
        )
        # Handle SDK version differences: stop_reason vs stopReason
        stop_reason = getattr(response, 'stop_reason', getattr(response, 'stopReason', None))
        if stop_reason == "refusal":
            raise RuntimeError("Claude declined to analyze this content")
        
        # Safely extract text from response content with defensive checks
        text = self._extract_text_from_response(response)
        
        parsed = self._extract_json(text)
        results = []
        by_index = {r.get("index"): r for r in parsed.get("results", [])}
        for i, original in enumerate(texts):
            r = by_index.get(i, {})
            label = str(r.get("label", "neutral")).lower()
            if label not in SentimentLabel._value2member_map_:
                label = SentimentLabel.NEUTRAL.value
            score = max(-1.0, min(1.0, float(r.get("score", 0.0))))
            results.append({
                "text": original,
                "label": label,
                "score": score,
                "emotion": str(r.get("emotion", "neutral")),
                "topics": [str(t) for t in r.get("topics", [])][:3],
            })
        return {"results": results, "summary": parsed.get("summary", "")}


# ==================== Rekognition helpers ====================
REKOGNITION_EMOTION_SCORES = {
    "HAPPY": 1.0, "CALM": 0.3, "SURPRISED": 0.2, "CONFUSED": -0.3,
    "SAD": -0.7, "ANGRY": -0.9, "DISGUSTED": -0.9, "FEAR": -0.6,
}


def score_face_emotions(face_details: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Turn Rekognition DetectFaces output into an aggregate visual sentiment score."""
    if not face_details:
        return {"faces": 0, "score": 0.0, "dominant_emotion": None}
    totals: Dict[str, float] = {}
    face_scores = []
    for face in face_details:
        emotions = face.get("Emotions", [])
        if not emotions:
            continue
        weight_sum = sum(e["Confidence"] for e in emotions) or 1.0
        face_scores.append(sum(REKOGNITION_EMOTION_SCORES.get(e["Type"], 0.0) * e["Confidence"]
                               for e in emotions) / weight_sum)
        for e in emotions:
            totals[e["Type"]] = totals.get(e["Type"], 0.0) + e["Confidence"]
    score = sum(face_scores) / len(face_scores) if face_scores else 0.0
    dominant = max(totals, key=totals.get) if totals else None
    return {"faces": len(face_details), "score": round(score, 4), "dominant_emotion": dominant}


# ==================== In-memory stream state ====================
class StreamState:
    """Rolling window of sentiment for one live stream."""

    def __init__(self, stream_id: str, window: int = 500):
        self.stream_id = stream_id
        self.window = window
        self.samples: List[Dict[str, Any]] = []
        self.created_at = datetime.utcnow()

    def add(self, sample: Dict[str, Any]):
        self.samples.append(sample)
        if len(self.samples) > self.window:
            self.samples = self.samples[-self.window:]

    def summary(self, last_seconds: int = 300) -> Dict[str, Any]:
        cutoff = datetime.utcnow() - timedelta(seconds=last_seconds)
        recent = [s for s in self.samples if s["timestamp"] >= cutoff.isoformat()]
        counts = {label.value: 0 for label in SentimentLabel}
        for s in recent:
            counts[s["label"]] = counts.get(s["label"], 0) + 1
        topics: Dict[str, int] = {}
        for s in recent:
            for t in s.get("topics", []):
                topics[t.lower()] = topics.get(t.lower(), 0) + 1
        avg = sum(s["score"] for s in recent) / len(recent) if recent else 0.0
        return {
            "stream_id": self.stream_id,
            "window_seconds": last_seconds,
            "sample_count": len(recent),
            "average_score": round(avg, 4),
            "label_counts": counts,
            "top_topics": sorted(topics, key=topics.get, reverse=True)[:5],
        }


class SentimentService:
    def __init__(self, analyzer: Optional[ClaudeSentimentAnalyzer] = None):
        self.analyzer = analyzer or ClaudeSentimentAnalyzer()
        self.streams: Dict[str, StreamState] = {}
        self.subscribers: Dict[str, Set[WebSocket]] = {}

    def stream(self, stream_id: str) -> StreamState:
        if stream_id not in self.streams:
            self.streams[stream_id] = StreamState(stream_id)
        return self.streams[stream_id]

    @staticmethod
    def _estimate_tokens(texts: List[str]) -> int:
        """Estimate token usage for a batch of texts (input + output)."""
        # Rough heuristic: 1 token ≈ 4 characters for English
        input_chars = sum(len(t) for t in texts)
        estimated_input_tokens = max(1, input_chars // 4)
        # Output: each text yields a JSON object ~100 tokens
        estimated_output_tokens = len(texts) * 100
        return estimated_input_tokens + estimated_output_tokens

    async def ingest(self, stream_id: str, source: str, texts: List[str]) -> Dict[str, Any]:
        # Apply Bedrock rate limiting per stream with token-based cost
        if RATE_LIMIT_ENABLED:
            # Estimate token cost for this batch
            estimated_tokens = self._estimate_tokens(texts)
            # Use per-stream rate limiting key for fair sharing
            allowed, metadata = await bedrock_rate_limiter.acquire(f"bedrock:{stream_id}", estimated_tokens)
            if not allowed:
                raise HTTPException(
                    status_code=status.HTTP_429_TOO_MANY_REQUESTS,
                    detail="Bedrock token rate limit exceeded. Please slow down.",
                    headers=bedrock_rate_limiter.get_headers(metadata)
                )
        
        loop = asyncio.get_running_loop()
        analysis = await loop.run_in_executor(None, self.analyzer.analyze, texts)
        now = datetime.utcnow().isoformat()
        state = self.stream(stream_id)
        for r in analysis["results"]:
            r.update({"id": str(uuid4()), "source": source, "timestamp": now})
            state.add(r)
        summary = state.summary()
        alert = None
        if summary["sample_count"] >= 5 and summary["average_score"] <= ALERT_THRESHOLD:
            alert = {"stream_id": stream_id, "type": "negative_sentiment_spike",
                     "average_score": summary["average_score"], "timestamp": now}
        if ENABLE_AWS:
            await loop.run_in_executor(None, self._persist, stream_id, analysis["results"], alert)
        payload = {"type": "sentiment_update", "summary": summary,
                   "llm_summary": analysis["summary"], "alert": alert}
        await self.broadcast(stream_id, payload)
        return {"results": analysis["results"], "summary": summary,
                "llm_summary": analysis["summary"], "alert": alert}

    def _persist(self, stream_id: str, results: List[Dict[str, Any]], alert: Optional[Dict[str, Any]]):
        from decimal import Decimal
        try:
            table = boto3.resource("dynamodb", region_name=AWS_REGION,
                                   config=AWSClientManager.BOTO3_CONFIG).Table(SENTIMENT_TABLE)
            with table.batch_writer() as batch:
                for r in results:
                    batch.put_item(Item={
                        "streamId": stream_id,
                        "timestamp": f"{r['timestamp']}#{r['id']}",
                        "sentimentScore": Decimal(str(r["score"])),
                        "label": r["label"], "emotion": r["emotion"],
                        "source": r["source"], "text": r["text"][:1000],
                    })
            if KINESIS_DATA_STREAM:
                AWSClientManager.get_client("kinesis", AWS_REGION).put_records(
                    StreamName=KINESIS_DATA_STREAM,
                    Records=[{"Data": json.dumps(r).encode(), "PartitionKey": stream_id} for r in results],
                )
            if alert:
                AWSClientManager.get_client("events", AWS_REGION).put_events(Entries=[{
                    "Source": "livestream.sentiment", "DetailType": "SentimentAlert",
                    "Detail": json.dumps(alert), "EventBusName": EVENT_BUS_NAME,
                }])
        except (ClientError, BotoCoreError) as e:
            logger.error("Failed to persist sentiment results", extra={"error": str(e), "stream_id": stream_id})

    async def broadcast(self, stream_id: str, payload: Dict[str, Any]):
        dead = set()
        for ws in self.subscribers.get(stream_id, set()):
            try:
                await ws.send_json(payload)
            except Exception:
                dead.add(ws)
        self.subscribers.get(stream_id, set()).difference_update(dead)


# ==================== API ====================
class TextIngestRequest(BaseModel):
    source: str = Field("chat", max_length=50, description="chat, twitter, transcript, ...")
    messages: List[str] = Field(..., min_length=1, max_length=50)


class FrameAnalysisRequest(BaseModel):
    image_base64: str = Field(..., description="JPEG/PNG frame, base64-encoded", max_length=MAX_IMAGE_BASE64_LENGTH)

    @validator('image_base64')
    def validate_base64(cls, v):
        if not v:
            raise ValueError("image_base64 cannot be empty")
        # Basic base64 format validation
        try:
            base64.b64decode(v, validate=True)
        except Exception:
            raise ValueError("image_base64 is not valid base64")
        return v


api_key_header = APIKeyHeader(name="x-api-key", auto_error=False)


def require_api_key(key: Optional[str] = Security(api_key_header)):
    if API_KEY and not hmac.compare_digest(key or "", API_KEY):
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Invalid API key")


def _validate_stream_id(stream_id: str) -> str:
    try:
        return InputValidator.validate_string(stream_id, "stream_id", max_length=64,
                                              pattern=InputValidator.ALPHANUMERIC_PATTERN)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))


async def rate_limit_dependency(request: Request, api_key: Optional[str] = Security(api_key_header)):
    """Rate limiting dependency for API endpoints."""
    if not RATE_LIMIT_ENABLED:
        return
    
    # Use API key as rate limit key if available, otherwise use client IP
    client_key = api_key or request.client.host if request.client else "unknown"
    allowed, metadata = await api_rate_limiter.acquire(f"api:{client_key}")
    
    # Add rate limit headers to response
    request.state.rate_limit_headers = api_rate_limiter.get_headers(metadata)
    
    if not allowed:
        raise HTTPException(
            status_code=status.HTTP_429_TOO_MANY_REQUESTS,
            detail="Rate limit exceeded. Please slow down.",
            headers=api_rate_limiter.get_headers(metadata)
        )


# Request size limit middleware
@app.middleware("http")
async def limit_request_size(request: Request, call_next):
    """Limit request body size to prevent DoS via large uploads."""
    content_length = request.headers.get("content-length")
    if content_length:
        content_length = int(content_length)
        # Limit to 20MB for frame uploads (base64 adds ~33% overhead)
        max_size = 20 * 1024 * 1024  # 20MB
        if content_length > max_size:
            return JSONResponse(
                status_code=413,
                content={"detail": f"Request body too large. Maximum size is {max_size} bytes."}
            )
    return await call_next(request)


service = SentimentService()

app = FastAPI(title="LiveStream Sentiment Pulse Analytics", version="1.0.0")
app.add_middleware(CORSMiddleware, allow_origins=os.getenv("ALLOWED_ORIGINS", "*").split(","),
                   allow_methods=["*"], allow_headers=["*"])


# ==================== Correlation ID Middleware ====================
@app.middleware("http")
async def correlation_id_middleware(request: Request, call_next):
    """Add correlation ID to request context and response headers."""
    # Get or generate correlation ID
    correlation_id = request.headers.get("x-correlation-id") or str(uuid4())
    
    # Set in context variable for logging
    if _correlation_id_var:
        token = _correlation_id_var.set(correlation_id)
    else:
        token = None
    
    # Add to request state for access in handlers
    request.state.correlation_id = correlation_id
    
    start_time = time.time()
    
    try:
        response = await call_next(request)
    finally:
        # Reset context variable
        if _correlation_id_var and token:
            _correlation_id_var.reset(token)
    
    # Add correlation ID to response headers
    response.headers["X-Correlation-ID"] = correlation_id
    
    # Add rate limit headers if present
    if hasattr(request.state, "rate_limit_headers"):
        for k, v in request.state.rate_limit_headers.items():
            response.headers[k] = v
    
    # Log request completion
    duration_ms = (time.time() - start_time) * 1000
    logger.info("HTTP request completed", extra={
        "method": request.method,
        "path": request.url.path,
        "status_code": response.status_code,
        "duration_ms": round(duration_ms, 2),
        "correlation_id": correlation_id,
    })
    
    return response


@app.on_event("startup")
async def startup_event():
    # Start background cleanup tasks for rate limiters
    api_rate_limiter.start_cleanup_task()
    bedrock_rate_limiter.start_cleanup_task()
    # Validate AWS credentials if enabled
    if ENABLE_AWS:
        try:
            AWSClientManager.validate_credentials()
        except Exception as e:
            logger.error("AWS credential validation failed on startup", extra={"error": str(e)})


@app.on_event("shutdown")
async def shutdown_event():
    # Stop background cleanup tasks
    await api_rate_limiter.stop_cleanup_task()
    await bedrock_rate_limiter.stop_cleanup_task()


@app.get("/health")
async def health():
    return {"status": "healthy", "model": BEDROCK_MODEL_ID, "streams": len(service.streams)}


@app.post("/streams/{stream_id}/messages", dependencies=[Depends(require_api_key), Depends(rate_limit_dependency)])
async def ingest_messages(stream_id: str, body: TextIngestRequest, request: Request):
    stream_id = _validate_stream_id(stream_id)
    texts = [t for t in (InputValidator.sanitize_text(m) for m in body.messages) if t]
    if not texts:
        raise HTTPException(status_code=400, detail="No usable message text")
    try:
        result = await service.ingest(stream_id, InputValidator.sanitize_text(body.source, 50), texts)
        # Add rate limit headers from Bedrock limiter if available
        if hasattr(request.state, "rate_limit_headers"):
            pass  # Already added by middleware
        return result
    except HTTPException:
        raise
    except (ValueError, RuntimeError) as e:
        logger.error("Sentiment analysis failed", extra={"error": str(e), "stream_id": stream_id})
        raise HTTPException(status_code=502, detail=f"Sentiment analysis failed: {e}")


@app.post("/streams/{stream_id}/frames", dependencies=[Depends(require_api_key), Depends(rate_limit_dependency)])
async def analyze_frame(stream_id: str, body: FrameAnalysisRequest):
    stream_id = _validate_stream_id(stream_id)
    try:
        image = base64.b64decode(body.image_base64, validate=True)
    except Exception:
        raise HTTPException(status_code=400, detail="image_base64 is not valid base64")
    
    # Validate image dimensions and format
    try:
        img = Image.open(io.BytesIO(image))
        img.verify()  # Verify it's a valid image
        # Reopen after verify (verify() closes the file)
        img = Image.open(io.BytesIO(image))
        width, height = img.size
        if width > MAX_IMAGE_DIMENSION or height > MAX_IMAGE_DIMENSION:
            raise HTTPException(
                status_code=400,
                detail=f"Image dimensions exceed maximum allowed ({MAX_IMAGE_DIMENSION}x{MAX_IMAGE_DIMENSION})"
            )
        # Check format
        if img.format not in ("JPEG", "PNG"):
            raise HTTPException(status_code=400, detail="Only JPEG and PNG images are supported")
    except HTTPException:
        raise
    except Exception as e:
        logger.warning("Invalid image format", extra={"error": str(e)})
        raise HTTPException(status_code=400, detail="Invalid image format")
    
    rekognition = AWSClientManager.get_client("rekognition", AWS_REGION)
    resp = await AWSClientManager.execute_with_backoff(
        rekognition.detect_faces, Image={"Bytes": image}, Attributes=["ALL"])
    result = score_face_emotions(resp.get("FaceDetails", []))
    result.update({"stream_id": stream_id, "timestamp": datetime.utcnow().isoformat()})
    await service.broadcast(stream_id, {"type": "visual_update", "visual": result})
    return result


@app.get("/streams/{stream_id}/summary", dependencies=[Depends(require_api_key), Depends(rate_limit_dependency)])
async def stream_summary(stream_id: str, window_seconds: int = 300):
    stream_id = _validate_stream_id(stream_id)
    if stream_id not in service.streams:
        raise HTTPException(status_code=404, detail="Unknown stream")
    return service.streams[stream_id].summary(
        InputValidator.validate_integer(window_seconds, "window_seconds", 10, 86400))


@app.websocket("/ws/streams/{stream_id}")
async def stream_socket(websocket: WebSocket, stream_id: str):
    if not InputValidator.ALPHANUMERIC_PATTERN.match(stream_id):
        await websocket.close(code=1008)
        return
    # Extract API key from Sec-WebSocket-Protocol subprotocol (format: "api-key.<key>")
    subprotocols = websocket.scope.get('subprotocols', [])
    api_key = None
    for proto in subprotocols:
        if proto.startswith('api-key.'):
            api_key = proto[8:]  # remove 'api-key.' prefix
            break
    if API_KEY and not hmac.compare_digest(api_key or "", API_KEY):
        await websocket.close(code=1008)
        return
    await websocket.accept()
    service.subscribers.setdefault(stream_id, set()).add(websocket)
    try:
        while True:
            await websocket.receive_text()  # keep-alive; clients only listen
    except WebSocketDisconnect:
        service.subscribers.get(stream_id, set()).discard(websocket)


if __name__ == "__main__":
    uvicorn.run(app, host=os.getenv("HOST", "0.0.0.0"), port=int(os.getenv("PORT", "8000")))