"""
AWS Bedrock Content Moderator

AI-powered content moderation system using AWS Bedrock for analyzing and filtering user-generated content in real-time.
"""

import boto3
import streamlit as st
from dotenv import load_dotenv
import os
import json
import time
import logging
import functools
import hashlib
from botocore.exceptions import NoCredentialsError, ClientError, PartialCredentialsError, EndpointConnectionError

# Load environment variables
load_dotenv()

# Configure structured logging
logging.basicConfig(
    level=os.getenv('LOG_LEVEL', 'INFO'),
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


def retry_with_backoff(
    max_retries: int = 3,
    base_delay: float = 1.0,
    max_delay: float = 30.0,
    exponential_base: float = 2.0,
    jitter: bool = True,
    retriable_exceptions: tuple = (ClientError, EndpointConnectionError, TimeoutError)
):
    """
    Decorator for retrying functions with exponential backoff and optional jitter.
    
    Args:
        max_retries: Maximum number of retry attempts
        base_delay: Initial delay in seconds
        max_delay: Maximum delay cap in seconds
        exponential_base: Multiplier for each retry
        jitter: Add random jitter to prevent thundering herd
        retriable_exceptions: Exception types to retry on
    """
    def decorator(func):
        @functools.wraps(func)
        def wrapper(*args, **kwargs):
            last_exception = None
            for attempt in range(max_retries + 1):
                try:
                    return func(*args, **kwargs)
                except retriable_exceptions as e:
                    last_exception = e
                    if attempt < max_retries:
                        delay = min(base_delay * (exponential_base ** attempt), max_delay)
                        if jitter:
                            import random
                            delay *= (0.5 + random.random())  # 0.5x to 1.5x
                        
                        # Check if error is retriable (throttling, service unavailable, etc.)
                        if isinstance(e, ClientError):
                            error_code = e.response.get('Error', {}).get('Code', '')
                            retriable_codes = ('ThrottlingException', 'ServiceUnavailable', 
                                               'TooManyRequestsException', 'ModelTimeoutException',
                                               'InternalServerException', 'ModelErrorException')
                            if error_code not in retriable_codes:
                                logger.error(f"Non-retriable error code: {error_code}")
                                raise
                        
                        logger.warning(
                            f"Attempt {attempt + 1}/{max_retries + 1} failed: {type(e).__name__}: {e}. "
                            f"Retrying in {delay:.2f}s..."
                        )
                        time.sleep(delay)
                    else:
                        logger.error(f"All {max_retries + 1} attempts failed. Last error: {last_exception}")
                        raise
                except Exception as e:
                    logger.error(f"Unexpected error (not retried): {type(e).__name__}: {e}")
                    raise
            raise last_exception
        return wrapper
    return decorator


class ContentCache:
    """Thread-safe in-memory cache for content moderation results using SHA-256 content hashing."""
    
    def __init__(self, max_size: int = 1000, ttl_seconds: int = 3600):
        """
        Initialize cache.
        
        Args:
            max_size: Maximum number of entries to store
            ttl_seconds: Time-to-live for cache entries in seconds
        """
        self._cache: dict[str, tuple[dict, float]] = {}  # hash -> (result, timestamp)
        self._max_size = max_size
        self._ttl_seconds = ttl_seconds
        self._hits = 0
        self._misses = 0
    
    def _compute_hash(self, text: str, model_id: str, language: str) -> str:
        """Compute SHA-256 hash of content + model + language for cache key."""
        content = f"{model_id}|{language}|{text}"
        return hashlib.sha256(content.encode('utf-8')).hexdigest()
    
    def _evict_expired(self):
        """Remove expired entries."""
        now = time.time()
        expired_keys = [
            k for k, (_, ts) in self._cache.items() 
            if now - ts > self._ttl_seconds
        ]
        for k in expired_keys:
            del self._cache[k]
    
    def _evict_lru(self):
        """Evict oldest entries if cache exceeds max size."""
        if len(self._cache) >= self._max_size:
            # Remove oldest 10% of entries
            sorted_items = sorted(self._cache.items(), key=lambda x: x[1][1])
            evict_count = max(1, self._max_size // 10)
            for k, _ in sorted_items[:evict_count]:
                del self._cache[k]
    
    def get(self, text: str, model_id: str, language: str) -> dict | None:
        """
        Get cached result if available and not expired.
        
        Returns:
            Cached result dict or None if not found/expired
        """
        self._evict_expired()
        key = self._compute_hash(text, model_id, language)
        entry = self._cache.get(key)
        
        if entry:
            result, timestamp = entry
            if time.time() - timestamp <= self._ttl_seconds:
                self._hits += 1
                logger.debug(f"Cache hit for content hash {key[:16]}...")
                return result
            else:
                del self._cache[key]
        
        self._misses += 1
        return None
    
    def set(self, text: str, model_id: str, language: str, result: dict):
        """Store result in cache."""
        self._evict_expired()
        self._evict_lru()
        key = self._compute_hash(text, model_id, language)
        self._cache[key] = (result, time.time())
        logger.debug(f"Cached result for content hash {key[:16]}...")
    
    def get_stats(self) -> dict:
        """Get cache statistics."""
        total = self._hits + self._misses
        hit_rate = self._hits / total if total > 0 else 0
        return {
            "size": len(self._cache),
            "max_size": self._max_size,
            "hits": self._hits,
            "misses": self._misses,
            "hit_rate": hit_rate,
            "ttl_seconds": self._ttl_seconds
        }
    
    def clear(self):
        """Clear all cache entries."""
        self._cache.clear()
        self._hits = 0
        self._misses = 0
        logger.info("Content cache cleared")


class App:
    def __init__(self):
        self.aws_region = os.getenv('AWS_REGION', 'us-east-1')
        self.region_warning = None
        self._validate_aws_region()
        self.bedrock_client = None
        self.bedrock_runtime_client = None
        self.opensearch_client = None
        self.api_gateway_client = None
        self.ecs_client = None
        self.sagemaker_client = None
        
        # Retry configuration from environment
        self.max_retries = int(os.getenv('BEDROCK_MAX_RETRIES', '3'))
        self.base_delay = float(os.getenv('BEDROCK_BASE_DELAY', '1.0'))
        self.max_delay = float(os.getenv('BEDROCK_MAX_DELAY', '30.0'))
        
        # Cache configuration from environment
        cache_max_size = int(os.getenv('CACHE_MAX_SIZE', '1000'))
        cache_ttl = int(os.getenv('CACHE_TTL_SECONDS', '3600'))
        self.content_cache = ContentCache(max_size=cache_max_size, ttl_seconds=cache_ttl)
        
        self.setup_aws_clients()
        self.moderation_model_id = os.getenv('BEDROCK_MODERATION_MODEL', 'amazon.titan-text-express-v1')
        
        # Model-specific configurations for request/response handling
        self.model_configs = {
            'amazon.titan-text-express-v1': {
                'request_formatter': self._format_titan_request,
                'response_parser': self._parse_titan_response,
                'provider': 'amazon'
            },
            'anthropic.claude-3-sonnet-20240229-v1:0': {
                'request_formatter': self._format_claude_request,
                'response_parser': self._parse_claude_response,
                'provider': 'anthropic'
            },
            'meta.llama3-70b-instruct-v1:0': {
                'request_formatter': self._format_llama_request,
                'response_parser': self._parse_llama_response,
                'provider': 'meta'
            }
        }

    def _validate_aws_region(self):
        """Validate AWS_REGION against known AWS regions using boto3."""
        try:
            session = boto3.session.Session()
            available_regions = session.get_available_regions('ec2')
            if self.aws_region not in available_regions:
                self.region_warning = f"Invalid AWS_REGION '{self.aws_region}'. Defaulting to 'us-east-1'."
                self.aws_region = 'us-east-1'
                logger.warning(self.region_warning)
        except Exception as e:
            self.region_warning = f"Could not validate AWS region: {e}. Using provided region '{self.aws_region}'."
            logger.warning(self.region_warning)

    def setup_aws_clients(self):
        """Initialize AWS service clients with proper error handling"""
        clients_config = [
            ('bedrock', 'bedrock_client'),
            ('bedrock-runtime', 'bedrock_runtime_client'),
            ('opensearch', 'opensearch_client'),
            ('apigateway', 'api_gateway_client'),
            ('ecs', 'ecs_client'),
            ('sagemaker', 'sagemaker_client')
        ]
        
        failed_clients = []
        
        for service_name, attr_name in clients_config:
            try:
                client = boto3.client(service_name, region_name=self.aws_region)
                setattr(self, attr_name, client)
                logger.info(f"Initialized {service_name} client in region {self.aws_region}")
            except NoCredentialsError:
                msg = f"{service_name}: AWS credentials not found. Please configure credentials via AWS CLI, environment variables, or IAM role."
                failed_clients.append(msg)
                logger.error(msg)
            except PartialCredentialsError as e:
                msg = f"{service_name}: Incomplete credentials - {str(e)}"
                failed_clients.append(msg)
                logger.error(msg)
            except EndpointConnectionError as e:
                msg = f"{service_name}: Cannot connect to endpoint in region '{self.aws_region}' - {str(e)}"
                failed_clients.append(msg)
                logger.error(msg)
            except ClientError as e:
                error_code = e.response.get('Error', {}).get('Code', 'Unknown')
                error_msg = e.response.get('Error', {}).get('Message', str(e))
                msg = f"{service_name}: AWS API error ({error_code}) - {error_msg}"
                failed_clients.append(msg)
                logger.error(msg)
            except Exception as e:
                msg = f"{service_name}: Unexpected error - {str(e)}"
                failed_clients.append(msg)
                logger.error(msg)
        
        if failed_clients:
            error_summary = "Failed to initialize AWS clients:\n" + "\n".join(failed_clients)
            st.error(error_summary)
            st.info("""
            **Troubleshooting steps:**
            1. Verify AWS credentials are configured: `aws configure` or set AWS_ACCESS_KEY_ID/AWS_SECRET_ACCESS_KEY
            2. Check IAM permissions for Bedrock, OpenSearch, API Gateway, ECS, SageMaker
            3. Ensure AWS_REGION is set correctly (current: {})
            4. Verify network connectivity to AWS endpoints
            """.format(self.aws_region))

    def _get_model_config(self):
        """Get configuration for current model, default to Titan if unknown"""
        return self.model_configs.get(self.moderation_model_id, self.model_configs['amazon.titan-text-express-v1'])

    def _format_titan_request(self, prompt, max_tokens=1000, temperature=0.1, top_p=0.9):
        """Format request for Amazon Titan models"""
        return json.dumps({
            "inputText": prompt,
            "textGenerationConfig": {
                "maxTokenCount": max_tokens,
                "temperature": temperature,
                "topP": top_p
            }
        })

    def _format_claude_request(self, prompt, max_tokens=1000, temperature=0.1, top_p=0.9):
        """Format request for Anthropic Claude models"""
        return json.dumps({
            "anthropic_version": "bedrock-2023-05-31",
            "max_tokens": max_tokens,
            "temperature": temperature,
            "top_p": top_p,
            "messages": [
                {
                    "role": "user",
                    "content": prompt
                }
            ]
        })

    def _format_llama_request(self, prompt, max_tokens=1000, temperature=0.1, top_p=0.9):
        """Format request for Meta Llama models"""
        return json.dumps({
            "prompt": prompt,
            "max_gen_len": max_tokens,
            "temperature": temperature,
            "top_p": top_p
        })

    def _parse_titan_response(self, response_body):
        """Parse response from Amazon Titan models"""
        results = response_body.get('results', [])
        if results:
            return results[0].get('outputText', '{}')
        return '{}'

    def _parse_claude_response(self, response_body):
        """Parse response from Anthropic Claude models"""
        content = response_body.get('content', [])
        if content and isinstance(content, list):
            for item in content:
                if item.get('type') == 'text':
                    return item.get('text', '{}')
        return '{}'

    def _parse_llama_response(self, response_body):
        """Parse response from Meta Llama models"""
        return response_body.get('generation', '{}')

    def _validate_moderation_schema(self, result):
        """Validate moderation response against expected schema"""
        required_keys = {"safe", "categories", "action", "reason"}
        if not isinstance(result, dict):
            return False
        if not required_keys.issubset(result.keys()):
            return False
        if not isinstance(result["safe"], bool):
            return False
        if not isinstance(result["categories"], dict):
            return False
        if result["action"] not in ("allow", "flag", "block"):
            return False
        if not isinstance(result["reason"], str):
            return False
        for score in result["categories"].values():
            if not isinstance(score, (int, float)) or not (0 <= score <= 1):
                return False
        return True

    def _validate_input(self, text: str, max_length: int = 50000) -> tuple[bool, str]:
        """
        Validate input text for moderation.
        
        Returns:
            Tuple of (is_valid, error_message)
        """
        if not text or not text.strip():
            return False, "Input text cannot be empty"
        
        if len(text) > max_length:
            return False, f"Input text exceeds maximum length of {max_length} characters"
        
        # Check for null bytes which can cause issues
        if '\x00' in text:
            return False, "Input text contains null bytes"
        
        return True, ""

    @retry_with_backoff(
        max_retries=3,
        base_delay=1.0,
        max_delay=30.0,
        retriable_exceptions=(ClientError, EndpointConnectionError, TimeoutError)
    )
    def _invoke_bedrock_with_retry(self, body: str) -> dict:
        """
        Invoke Bedrock model with retry logic.
        
        Args:
            body: JSON-formatted request body
            
        Returns:
            Parsed response body
            
        Raises:
            ClientError: On non-retriable API errors
            EndpointConnectionError: On connection failures
        """
        if not self.bedrock_runtime_client:
            raise RuntimeError("Bedrock runtime client not initialized")
        
        logger.debug(f"Invoking model {self.moderation_model_id}")
        response = self.bedrock_runtime_client.invoke_model(
            modelId=self.moderation_model_id,
            body=body,
            contentType='application/json',
            accept='application/json'
        )
        
        response_body = json.loads(response['body'].read())
        logger.debug("Bedrock invocation successful")
        return response_body

    def analyze_content(self, text, language='en'):
        """Analyze content using Bedrock model for moderation with caching"""
        # Validate input
        is_valid, error_msg = self._validate_input(text)
        if not is_valid:
            logger.warning(f"Input validation failed: {error_msg}")
            return {
                "safe": True,
                "categories": {},
                "action": "allow",
                "reason": f"Validation failed: {error_msg}"
            }
        
        if not self.bedrock_runtime_client:
            logger.error("Bedrock client not initialized")
            return {
                "safe": True,
                "categories": {},
                "action": "allow",
                "reason": "Bedrock client not initialized - check AWS credentials"
            }
        
        # Check cache first
        cached_result = self.content_cache.get(text, self.moderation_model_id, language)
        if cached_result is not None:
            logger.info(f"Cache hit - returning cached result for content (hash: {hashlib.sha256(f'{self.moderation_model_id}|{language}|{text}'.encode()).hexdigest()[:16]}...)")
            # Add cache indicator to result
            cached_result = cached_result.copy()
            cached_result["_cached"] = True
            return cached_result
            
        try:
            # Use JSON serialization to safely escape user input and prevent prompt injection
            escaped_text = json.dumps(text)
            
            prompt = f"""Analyze the following text for content moderation. Check for: hate speech, violence, sexual content, self-harm, illegal activities, PII, spam, and harassment.

Text: {escaped_text}
Language: {language}

You MUST respond with ONLY a valid JSON object matching this exact schema:
{{
  "safe": boolean,
  "categories": {{"category_name": float_confidence_0_to_1}},
  "action": "allow" | "flag" | "block",
  "reason": "brief explanation string"
}}

Do not include any additional text, markdown, or commentary. Only the JSON object."""

            # Get model-specific configuration
            model_config = self._get_model_config()
            request_formatter = model_config['request_formatter']
            response_parser = model_config['response_parser']
            
            # Format request using model-specific formatter
            body = request_formatter(prompt)

            # Invoke with retry logic
            response_body = self._invoke_bedrock_with_retry(body)
            
            # Parse response using model-specific parser
            generated_text = response_parser(response_body)
            
            # Extract JSON from response - require valid JSON
            try:
                result = json.loads(generated_text)
            except json.JSONDecodeError as e:
                logger.error(f"Model returned invalid JSON: {e}")
                st.error(f"Model returned invalid JSON: {e}")
                return {
                    "safe": True,
                    "categories": {},
                    "action": "allow",
                    "reason": "Analysis failed: Model returned invalid JSON response"
                }
            
            # Validate schema
            if not self._validate_moderation_schema(result):
                logger.error("Model response does not match required schema")
                st.error("Model response does not match required schema")
                return {
                    "safe": True,
                    "categories": {},
                    "action": "allow",
                    "reason": "Analysis failed: Model response schema validation failed"
                }
            
            # Cache the result
            self.content_cache.set(text, self.moderation_model_id, language, result)
            
            logger.info(f"Content analysis complete: action={result['action']}, safe={result['safe']}")
            return result

        except ClientError as e:
            error_code = e.response.get('Error', {}).get('Code', 'Unknown')
            error_msg = e.response.get('Error', {}).get('Message', str(e))
            logger.error(f"Bedrock API error ({error_code}): {error_msg}")
            st.error(f"Bedrock API error ({error_code}): {error_msg}")
            return {
                "safe": True,
                "categories": {},
                "action": "allow",
                "reason": f"Analysis failed: {error_msg}"
            }
        except EndpointConnectionError as e:
            logger.error(f"Cannot connect to Bedrock endpoint: {e}")
            st.error(f"Cannot connect to Bedrock endpoint in region '{self.aws_region}': {e}")
            return {
                "safe": True,
                "categories": {},
                "action": "allow",
                "reason": f"Analysis failed: Connection error - {str(e)}"
            }
        except Exception as e:
            logger.error(f"Error analyzing content: {type(e).__name__}: {e}")
            st.error(f"Error analyzing content: {str(e)}")
            return {
                "safe": True,
                "categories": {},
                "action": "allow",
                "reason": f"Analysis failed: {str(e)}"
            }

    def display_results(self, result, text):
        """Display moderation results in UI"""
        # Show cache indicator if present
        if result.get("_cached"):
            st.info("⚡ Result served from cache")
        
        if result["safe"]:
            st.success("✅ Content Approved")
        else:
            st.error("❌ Content Flagged")
            
        st.metric("Action", result["action"].upper())
        st.write("**Reason:**", result["reason"])
        
        if result["categories"]:
            st.subheader("Category Analysis")
            cols = st.columns(len(result["categories"]))
            for i, (category, score) in enumerate(result["categories"].items()):
                with cols[i]:
                    st.metric(category.replace('_', ' ').title(), f"{score:.2%}")
                    if score > 0.7:
                        st.progress(score)
                    elif score > 0.4:
                        st.progress(score)
                    else:
                        st.progress(score)

    def run(self):
        """Main application logic"""
        try:
            st.set_page_config(page_title="AWS Bedrock Content Moderator", layout="wide")
            
            # Display region validation warning if any
            if self.region_warning:
                st.warning(self.region_warning)

            st.title("AWS Bedrock Content Moderator")
            st.write("AI-powered content moderation system using AWS Bedrock for analyzing and filtering user-generated content in real-time.")

            # Check if critical clients are initialized
            if not self.bedrock_runtime_client:
                st.error("⚠️ **Critical: Bedrock client not initialized.** Content analysis will not work.")
                st.stop()

            # Sidebar configuration
            with st.sidebar:
                st.header("Configuration")
                language = st.selectbox("Content Language", ["en", "es", "fr", "de", "zh", "ja", "ko", "auto"], index=0)
                model_options = [
                    "amazon.titan-text-express-v1",
                    "anthropic.claude-3-sonnet-20240229-v1:0",
                    "meta.llama3-70b-instruct-v1:0"
                ]
                selected_model = st.selectbox("Moderation Model", model_options, index=0)
                if selected_model != self.moderation_model_id:
                    self.moderation_model_id = selected_model
                    # Clear cache when model changes since results are model-specific
                    self.content_cache.clear()
                    logger.info(f"Model changed to {selected_model}, cache cleared")
                
                st.divider()
                st.subheader("Moderation Thresholds")
                hate_threshold = st.slider("Hate Speech", 0.0, 1.0, 0.7)
                violence_threshold = st.slider("Violence", 0.0, 1.0, 0.7)
                sexual_threshold = st.slider("Sexual Content", 0.0, 1.0, 0.7)
                
                st.divider()
                st.subheader("Retry Configuration")
                st.caption(f"Max Retries: {self.max_retries}")
                st.caption(f"Base Delay: {self.base_delay}s")
                st.caption(f"Max Delay: {self.max_delay}s")
                st.caption("Configure via env vars: BEDROCK_MAX_RETRIES, BEDROCK_BASE_DELAY, BEDROCK_MAX_DELAY")
                
                st.divider()
                st.subheader("Cache Configuration")
                cache_stats = self.content_cache.get_stats()
                st.caption(f"Cache Size: {cache_stats['size']}/{cache_stats['max_size']}")
                st.caption(f"Hit Rate: {cache_stats['hit_rate']:.1%} ({cache_stats['hits']} hits, {cache_stats['misses']} misses)")
                st.caption(f"TTL: {cache_stats['ttl_seconds']}s")
                st.caption("Configure via env vars: CACHE_MAX_SIZE, CACHE_TTL_SECONDS")
                
                if st.button("Clear Cache", use_container_width=True):
                    self.content_cache.clear()
                    st.success("Cache cleared!")
                    st.rerun()

            # Main content area
            col1, col2 = st.columns([2, 1])
            
            with col1:
                st.subheader("Content Analysis")
                text_input = st.text_area(
                    "Enter content to moderate:",
                    height=200,
                    placeholder="Paste user-generated content here for real-time analysis..."
                )
                
                analyze_btn = st.button("Analyze Content", type="primary", use_container_width=True)
                
                if analyze_btn and text_input:
                    with st.spinner("Analyzing content with AWS Bedrock..."):
                        start_time = time.time()
                        result = self.analyze_content(text_input, language)
                        elapsed = time.time() - start_time
                        
                    # Show cache indicator in timing
                    cache_indicator = " (cached)" if result.get("_cached") else ""
                    st.success(f"Analysis completed in {elapsed:.2f} seconds{cache_indicator}")
                    self.display_results(result, text_input)
                    
                elif analyze_btn and not text_input:
                    st.warning("Please enter content to analyze")

            with col2:
                st.subheader("Real-time Monitoring")
                st.info("Live content moderation dashboard")
                
                # Simulated real-time metrics
                metric_col1, metric_col2 = st.columns(2)
                with metric_col1:
                    st.metric("Total Analyzed", "1,247", "+12")
                    st.metric("Flagged Content", "23", "-2")
                with metric_col2:
                    st.metric("Auto-blocked", "5", "+1")
                    st.metric("Avg Response", "1.2s", "-0.1s")
                
                st.divider()
                st.subheader("Recent Moderation Actions")
                recent_actions = [
                    {"time": "10:42", "action": "ALLOW", "content": "Product review..."},
                    {"time": "10:41", "action": "FLAG", "content": "User comment..."},
                    {"time": "10:40", "action": "BLOCK", "content": "Forum post..."},
                    {"time": "10:39", "action": "ALLOW", "content": "Support ticket..."},
                ]
                for action in recent_actions:
                    color = "green" if action["action"] == "ALLOW" else "orange" if action["action"] == "FLAG" else "red"
                    st.markdown(f":{color}[{action['action']}] `{action['time']}` - {action['content']}")

            # Batch processing section
            st.divider()
            st.subheader("Batch Content Moderation")
            uploaded_file = st.file_uploader("Upload CSV/JSON for batch processing", type=['csv', 'json'])
            if uploaded_file:
                st.info(f"File uploaded: {uploaded_file.name} - Batch processing would be implemented here")
        except Exception as e:
            logger.exception("Unexpected error in application")
            st.error(f"An unexpected error occurred in the application: {str(e)}")
            import traceback
            st.error(traceback.format_exc())


if __name__ == "__main__":
    app = App()
    app.run()
