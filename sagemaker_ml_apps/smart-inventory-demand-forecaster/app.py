import os
import json
import logging
from datetime import datetime, timedelta
from typing import List, Dict, Optional, Any, Tuple
from decimal import Decimal
from enum import Enum
import re
from functools import lru_cache
import hashlib
import threading
import time

import boto3
from botocore.config import Config
from botocore.exceptions import ClientError, NoCredentialsError
from fastapi import FastAPI, HTTPException, BackgroundTasks, Depends, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field, validator
from opensearchpy import OpenSearch, RequestsHttpConnection
from requests_aws4auth import AWS4Auth
import pandas as pd
import numpy as np
from scipy import stats

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

# Environment configuration
AWS_REGION = os.getenv('AWS_REGION', 'us-east-1')
S3_BUCKET = os.getenv('S3_BUCKET', 'inventory-forecaster-data')
OPENSEARCH_ENDPOINT = os.getenv('OPENSEARCH_ENDPOINT', '')
SAGEMAKER_ROLE_ARN = os.getenv('SAGEMAKER_ROLE_ARN', '')
API_GATEWAY_URL = os.getenv('API_GATEWAY_URL', '')
EVENTBRIDGE_BUS_NAME = os.getenv('EVENTBRIDGE_BUS_NAME', 'inventory-events')
CLOUDWATCH_NAMESPACE = os.getenv('CLOUDWATCH_NAMESPACE', 'InventoryForecaster')
ALLOWED_ORIGINS = os.getenv('ALLOWED_ORIGINS', '').split(',') if os.getenv('ALLOWED_ORIGINS') else []

# Forecast cache configuration
FORECAST_CACHE_TTL_SECONDS = int(os.getenv('FORECAST_CACHE_TTL_SECONDS', '3600'))  # 1 hour default
FORECAST_CACHE_MAX_SIZE = int(os.getenv('FORECAST_CACHE_MAX_SIZE', '500'))

# Boto3 configuration with connection pooling and retries
BOTO3_CONFIG = Config(
    max_pool_connections=50,
    retries={
        'max_attempts': 3,
        'mode': 'adaptive'
    }
)

_boto3_session = boto3.Session()


def get_s3_client():
    return _boto3_session.client('s3', region_name=AWS_REGION, config=BOTO3_CONFIG)


def get_sagemaker_client():
    return _boto3_session.client('sagemaker', region_name=AWS_REGION, config=BOTO3_CONFIG)


def get_sagemaker_runtime_client():
    return _boto3_session.client('sagemaker-runtime', region_name=AWS_REGION, config=BOTO3_CONFIG)


def get_lambda_client():
    return _boto3_session.client('lambda', region_name=AWS_REGION, config=BOTO3_CONFIG)


def get_apigateway_client():
    return _boto3_session.client('apigatewayv2', region_name=AWS_REGION, config=BOTO3_CONFIG)


def get_ecs_client():
    return _boto3_session.client('ecs', region_name=AWS_REGION, config=BOTO3_CONFIG)


def get_eventbridge_client():
    return _boto3_session.client('events', region_name=AWS_REGION, config=BOTO3_CONFIG)


def get_cloudwatch_client():
    return _boto3_session.client('cloudwatch', region_name=AWS_REGION, config=BOTO3_CONFIG)


def get_secretsmanager_client():
    return _boto3_session.client('secretsmanager', region_name=AWS_REGION, config=BOTO3_CONFIG)


# ==================== Forecast Cache ====================
class ForecastCache:
    """Thread-safe in-memory cache for forecast results with TTL and size limits."""
    
    def __init__(self, ttl_seconds: int = 3600, max_size: int = 500):
        self._cache: Dict[str, Tuple[Any, float]] = {}  # key -> (value, expiry_timestamp)
        self._ttl = ttl_seconds
        self._max_size = max_size
        self._lock = threading.RLock()
        self._hits = 0
        self._misses = 0
    
    def _make_key(self, product_id: str, warehouse_id: str, horizon: int, 
                  data_hash: str, method: str) -> str:
        """Create a cache key from forecast parameters and data fingerprint."""
        raw = f"{product_id}|{warehouse_id}|{horizon}|{data_hash}|{method}"
        return hashlib.sha256(raw.encode()).hexdigest()[:32]
    
    def _compute_data_hash(self, df: pd.DataFrame) -> str:
        """Compute a hash of the historical data to detect changes."""
        if df.empty:
            return "empty"
        # Use last date, row count, and demand sum as a lightweight fingerprint
        last_date = df['date'].max()
        row_count = len(df)
        demand_sum = df['demand'].sum()
        raw = f"{last_date.isoformat()}|{row_count}|{demand_sum:.2f}"
        return hashlib.md5(raw.encode()).hexdigest()[:16]
    
    def get(self, product_id: str, warehouse_id: str, horizon: int, 
            df: pd.DataFrame, method: str) -> Optional[pd.DataFrame]:
        """Retrieve cached forecast if valid."""
        data_hash = self._compute_data_hash(df)
        key = self._make_key(product_id, warehouse_id, horizon, data_hash, method)
        
        with self._lock:
            entry = self._cache.get(key)
            if entry is None:
                self._misses += 1
                return None
            
            value, expiry = entry
            if time.time() > expiry:
                del self._cache[key]
                self._misses += 1
                return None
            
            self._hits += 1
            logger.info(f"Forecast cache hit for {product_id}/{warehouse_id} (method={method})")
            return value.copy()  # Return copy to prevent mutation
    
    def set(self, product_id: str, warehouse_id: str, horizon: int,
            df: pd.DataFrame, method: str, forecast: pd.DataFrame) -> None:
        """Store forecast in cache."""
        data_hash = self._compute_data_hash(df)
        key = self._make_key(product_id, warehouse_id, horizon, data_hash, method)
        
        with self._lock:
            # Evict expired entries if cache is full
            if len(self._cache) >= self._max_size:
                self._evict_expired()
                # If still full, remove oldest entry
                if len(self._cache) >= self._max_size:
                    oldest_key = min(self._cache.keys(), key=lambda k: self._cache[k][1])
                    del self._cache[oldest_key]
            
            expiry = time.time() + self._ttl
            self._cache[key] = (forecast.copy(), expiry)
            logger.info(f"Forecast cached for {product_id}/{warehouse_id} (method={method}, ttl={self._ttl}s)")
    
    def _evict_expired(self) -> None:
        """Remove all expired entries."""
        now = time.time()
        expired_keys = [k for k, (_, exp) in self._cache.items() if exp <= now]
        for k in expired_keys:
            del self._cache[k]
    
    def get_stats(self) -> Dict[str, Any]:
        """Return cache statistics."""
        with self._lock:
            total = self._hits + self._misses
            hit_rate = self._hits / total if total > 0 else 0.0
            return {
                'size': len(self._cache),
                'max_size': self._max_size,
                'hits': self._hits,
                'misses': self._misses,
                'hit_rate': round(hit_rate, 3),
                'ttl_seconds': self._ttl
            }
    
    def clear(self) -> None:
        """Clear all cache entries."""
        with self._lock:
            self._cache.clear()
            self._hits = 0
            self._misses = 0


# Initialize forecast cache
forecast_cache = ForecastCache(ttl_seconds=FORECAST_CACHE_TTL_SECONDS, max_size=FORECAST_CACHE_MAX_SIZE)


# Initialize FastAPI app
app = FastAPI(
    title="Smart Inventory Demand Forecaster",
    description="AI-powered inventory management and demand forecasting system",
    version="1.0.0"
)

# CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=ALLOWED_ORIGINS if ALLOWED_ORIGINS else ["http://localhost:3000"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# Pydantic models
class AlertSeverity(str, Enum):
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"
    CRITICAL = "critical"


class ForecastRequest(BaseModel):
    product_id: str = Field(..., description="Unique product identifier")
    warehouse_id: str = Field(..., description="Warehouse identifier")
    forecast_horizon: int = Field(30, ge=1, le=365, description="Days to forecast")
    include_confidence_intervals: bool = Field(True)


class InventoryAlert(BaseModel):
    product_id: str
    warehouse_id: str
    current_stock: int
    reorder_point: int
    severity: AlertSeverity
    message: str
    timestamp: datetime = Field(default_factory=datetime.utcnow)


class ReorderCalculation(BaseModel):
    product_id: str
    warehouse_id: str
    current_stock: int
    average_daily_demand: float
    lead_time_days: int
    safety_stock: int
    reorder_point: int
    economic_order_quantity: int


class WhatIfScenario(BaseModel):
    product_id: str
    warehouse_id: str
    scenario_name: str
    demand_multiplier: float = Field(1.0, ge=0.1, le=10.0)
    duration_days: int = Field(7, ge=1, le=90)
    start_date: datetime


class AnomalyDetection(BaseModel):
    product_id: str
    warehouse_id: str
    date: datetime
    expected_demand: float
    actual_demand: float
    anomaly_score: float
    is_anomaly: bool


# OpenSearch client initialization
def get_opensearch_client() -> Optional[OpenSearch]:
    """Initialize and return OpenSearch client with AWS authentication."""
    if not OPENSEARCH_ENDPOINT:
        logger.warning("OpenSearch endpoint not configured")
        return None
    
    try:
        session = boto3.Session()
        credentials = session.get_credentials()
        
        if credentials is None:
            logger.error("AWS credentials not found. Ensure IAM role is properly configured.")
            return None
        
        # Refresh credentials to ensure they're current
        frozen_credentials = credentials.get_frozen_credentials()
        
        if not frozen_credentials.access_key or not frozen_credentials.secret_key:
            logger.error("Invalid AWS credentials: missing access key or secret key")
            return None
        
        awsauth = AWS4Auth(
            frozen_credentials.access_key,
            frozen_credentials.secret_key,
            AWS_REGION,
            'es',
            session_token=frozen_credentials.token if frozen_credentials.token else None
        )
        
        client = OpenSearch(
            hosts=[{'host': OPENSEARCH_ENDPOINT, 'port': 443}],
            http_auth=awsauth,
            use_ssl=True,
            verify_certs=True,
            connection_class=RequestsHttpConnection
        )
        return client
    except NoCredentialsError:
        logger.error("No AWS credentials found. Please configure IAM role or credentials.")
        return None
    except Exception:
        logger.error("Failed to initialize OpenSearch client")
        return None


opensearch_client = get_opensearch_client()


# Utility functions
def publish_cloudwatch_metric(metric_name: str, value: float, unit: str = 'Count', 
                              dimensions: Optional[List[Dict]] = None):
    """Publish custom metrics to CloudWatch."""
    try:
        metric_data = {
            'MetricName': metric_name,
            'Value': value,
            'Unit': unit,
            'Timestamp': datetime.utcnow()
        }
        
        if dimensions:
            metric_data['Dimensions'] = dimensions
        
        get_cloudwatch_client().put_metric_data(
            Namespace=CLOUDWATCH_NAMESPACE,
            MetricData=[metric_data]
        )
        logger.info(f"Published metric {metric_name}: {value}")
    except ClientError as e:
        logger.error(f"Failed to publish CloudWatch metric: {str(e)}")


def publish_event(detail_type: str, detail: Dict[str, Any]):
    """Publish event to EventBridge."""
    try:
        get_eventbridge_client().put_events(
            Entries=[{
                'Source': 'inventory.forecaster',
                'DetailType': detail_type,
                'Detail': json.dumps(detail, default=str),
                'EventBusName': EVENTBRIDGE_BUS_NAME
            }]
        )
        logger.info(f"Published event: {detail_type}")
    except ClientError as e:
        logger.error(f"Failed to publish event: {str(e)}")


def sanitize_string(value: str, max_length: int = 1000) -> str:
    """Sanitize string values by removing control characters and limiting length.
    
    Note: This function does NOT perform XSS filtering. XSS prevention must be
    handled at render time with context-aware output encoding (HTML, JS, CSS, URL, etc.).
    """
    if not isinstance(value, str):
        return str(value)
    
    # Remove control characters and limit length
    sanitized = re.sub(r'[\x00-\x1f\x7f-\x9f]', '', value)
    sanitized = sanitized[:max_length]
    
    return sanitized.strip()


def validate_and_sanitize_document(document: Dict[str, Any], allowed_fields: Optional[List[str]] = None) -> Dict[str, Any]:
    """Validate and sanitize document content before indexing."""
    if not isinstance(document, dict):
        raise ValueError("Document must be a dictionary")
    
    sanitized_doc = {}
    
    # Define allowed field types and their validators
    allowed_types = (str, int, float, bool, datetime, type(None))
    
    for key, value in document.items():
        # Sanitize key
        sanitized_key = sanitize_string(str(key), max_length=255)
        
        # Skip if key is empty after sanitization
        if not sanitized_key:
            logger.warning(f"Skipping invalid key: {key}")
            continue
        
        # Check if field is allowed (if whitelist provided)
        if allowed_fields and sanitized_key not in allowed_fields:
            logger.warning(f"Skipping non-whitelisted field: {sanitized_key}")
            continue
        
        # Sanitize value based on type
        if value is None:
            sanitized_doc[sanitized_key] = None
        elif isinstance(value, bool):
            sanitized_doc[sanitized_key] = value
        elif isinstance(value, (int, float)):
            # Validate numeric ranges
            if isinstance(value, float) and (np.isnan(value) or np.isinf(value)):
                logger.warning(f"Skipping invalid numeric value for {sanitized_key}")
                continue
            sanitized_doc[sanitized_key] = value
        elif isinstance(value, str):
            sanitized_doc[sanitized_key] = sanitize_string(value)
        elif isinstance(value, datetime):
            sanitized_doc[sanitized_key] = value.isoformat()
        elif isinstance(value, (list, tuple)):
            # Recursively sanitize list items
            sanitized_list = []
            for item in value[:100]:  # Limit list size
                if isinstance(item, dict):
                    sanitized_list.append(validate_and_sanitize_document(item))
                elif isinstance(item, allowed_types):
                    if isinstance(item, str):
                        sanitized_list.append(sanitize_string(item))
                    else:
                        sanitized_list.append(item)
            sanitized_doc[sanitized_key] = sanitized_list
        elif isinstance(value, dict):
            # Recursively sanitize nested dictionaries
            sanitized_doc[sanitized_key] = validate_and_sanitize_document(value)
        else:
            # Convert other types to string and sanitize
            sanitized_doc[sanitized_key] = sanitize_string(str(value))
    
    return sanitized_doc


def store_in_opensearch(index: str, document: Dict[str, Any], doc_id: Optional[str] = None):
    """Store document in OpenSearch for analysis and visualization."""
    if not opensearch_client:
        logger.warning("OpenSearch client not available")
        return
    
    try:
        # Validate and sanitize the document
        sanitized_document = validate_and_sanitize_document(document)
        
        # Sanitize index name
        sanitized_index = re.sub(r'[^a-z0-9_\-]', '', index.lower())
        if not sanitized_index:
            raise ValueError("Invalid index name")
        
        # Sanitize doc_id if provided
        if doc_id:
            sanitized_doc_id = sanitize_string(str(doc_id), max_length=512)
            opensearch_client.index(index=sanitized_index, body=sanitized_document, id=sanitized_doc_id)
        else:
            opensearch_client.index(index=sanitized_index, body=sanitized_document)
        
        logger.info(f"Stored document in OpenSearch index: {sanitized_index}")
    except ValueError as e:
        logger.error(f"Validation error storing in OpenSearch: {str(e)}")
    except Exception as e:
        logger.error(f"Failed to store in OpenSearch: {str(e)}")


def load_historical_data(product_id: str, warehouse_id: str, days: int = 365) -> pd.DataFrame:
    """Load historical sales data from S3."""
    try:
        key = f"historical_data/{warehouse_id}/{product_id}.csv"
        obj = get_s3_client().get_object(Bucket=S3_BUCKET, Key=key)
        
        # Define expected schema
        expected_columns = ['date', 'demand', 'price', 'promotions']
        expected_dtypes = {
            'demand': 'float64',
            'price': 'float64',
            'promotions': 'float64'
        }
        
        try:
            # Read CSV with error handling - use 'warn' to log bad lines, fallback to 'skip' for older pandas
            try:
                df = pd.read_csv(
                    obj['Body'],
                    parse_dates=['date'],
                    on_bad_lines='warn',
                    encoding='utf-8'
                )
            except TypeError:
                # Older pandas version doesn't support 'warn'
                logger.warning("Pandas version does not support on_bad_lines='warn', falling back to 'skip'. Bad lines will be skipped without individual warnings.")
                df = pd.read_csv(
                    obj['Body'],
                    parse_dates=['date'],
                    on_bad_lines='skip',
                    encoding='utf-8'
                )
            
            # Log number of rows read
            logger.info(f"Read {len(df)} rows from historical data for {product_id} in {warehouse_id}")
            
            # Validate row count against expected minimum (at least 10 rows for meaningful analysis)
            MIN_EXPECTED_ROWS = 10
            if len(df) < MIN_EXPECTED_ROWS:
                logger.warning(f"Only {len(df)} rows found for {product_id} in {warehouse_id}, expected at least {MIN_EXPECTED_ROWS}. This may indicate data quality issues.")
            
            # Validate required columns exist
            missing_columns = set(expected_columns) - set(df.columns)
            if missing_columns:
                logger.error(f"Missing required columns: {missing_columns}")
                raise ValueError(f"CSV missing required columns: {missing_columns}")
            
            # Validate and convert data types
            for col, dtype in expected_dtypes.items():
                if col in df.columns:
                    try:
                        df[col] = pd.to_numeric(df[col], errors='coerce')
                    except Exception as e:
                        logger.error(f"Failed to convert column {col} to numeric: {str(e)}")
                        raise ValueError(f"Invalid data type in column {col}")
            
            # Validate date column
            if not pd.api.types.is_datetime64_any_dtype(df['date']):
                try:
                    df['date'] = pd.to_datetime(df['date'], errors='coerce')
                except Exception as e:
                    logger.error(f"Failed to parse date column: {str(e)}")
                    raise ValueError("Invalid date format in CSV")
            
            # Remove rows with invalid data
            initial_rows = len(df)
            df = df.dropna(subset=['date', 'demand'])
            dropped_rows = initial_rows - len(df)
            if dropped_rows > 0:
                logger.warning(f"Dropped {dropped_rows} rows with invalid data")
            
            # Validate data ranges
            if (df['demand'] < 0).any():
                logger.warning("Negative demand values found, setting to 0")
                df.loc[df['demand'] < 0, 'demand'] = 0
            
            if (df['price'] < 0).any():
                logger.warning("Negative price values found, setting to 0")
                df.loc[df['price'] < 0, 'price'] = 0
            
            # Filter to requested time period
            cutoff_date = datetime.utcnow() - timedelta(days=days)
            df = df[df['date'] >= cutoff_date]
            
            if df.empty:
                logger.warning(f"No valid data found for {product_id} in {warehouse_id} after filtering")
                return pd.DataFrame(columns=expected_columns)
            
            return df.sort_values('date')
            
        except pd.errors.ParserError as e:
            logger.error(f"CSV parsing error for {product_id}: {str(e)}")
            raise ValueError(f"Could not parse historical data for {product_id}") from e

    except ClientError as e:
        code = e.response.get('Error', {}).get('Code', '')
        if code in ('NoSuchKey', '404'):
            logger.warning(f"No historical data for {product_id} in {warehouse_id}")
            return pd.DataFrame(columns=['date', 'demand', 'price', 'promotions'])
        logger.error(f"S3 error loading historical data: {str(e)}")
        raise


# ==================== Forecasting ====================
SAGEMAKER_ENDPOINT_NAME = os.getenv('SAGEMAKER_ENDPOINT_NAME', '')
MIN_HISTORICAL_DAYS = int(os.getenv('MIN_HISTORICAL_DAYS', '14'))
CONFIDENCE_INTERVAL = float(os.getenv('CONFIDENCE_INTERVAL', '0.95'))


@lru_cache(maxsize=128)
def _cached_residual_std(series_values: tuple) -> float:
    """Compute residual standard deviation with caching."""
    series = pd.Series(series_values)
    return float((series - series.rolling(7, min_periods=1).mean()).std() or 0.0)


def statistical_forecast(df: pd.DataFrame, horizon: int, confidence: float = CONFIDENCE_INTERVAL) -> pd.DataFrame:
    """Day-of-week-seasonal exponential smoothing; used when no SageMaker endpoint is available."""
    series = df.set_index('date')['demand'].astype(float).resample('D').sum()
    if len(series) < MIN_HISTORICAL_DAYS:
        raise ValueError(f"Need at least {MIN_HISTORICAL_DAYS} days of history, got {len(series)}")
    level = series.ewm(alpha=0.3, adjust=False).mean().iloc[-1]
    overall = series.mean() or 1.0
    weekday_factor = (series.groupby(series.index.dayofweek).mean() / overall).reindex(range(7)).fillna(1.0)
    # Use cached residual standard deviation
    residual_std = _cached_residual_std(tuple(series.values))
    z = float(stats.norm.ppf(0.5 + confidence / 2))
    dates = pd.date_range(series.index[-1] + timedelta(days=1), periods=horizon, freq='D')
    mean = np.array([level * weekday_factor[d.dayofweek] for d in dates])
    width = z * residual_std * np.sqrt(np.arange(1, horizon + 1) / 7 + 1)
    return pd.DataFrame({'date': dates, 'mean': np.maximum(mean, 0),
                         'lower': np.maximum(mean - width, 0), 'upper': mean + width})


def sagemaker_forecast(df: pd.DataFrame, horizon: int) -> Optional[pd.DataFrame]:
    """Query a DeepAR endpoint; returns None if not configured or the call fails."""
    if not SAGEMAKER_ENDPOINT_NAME:
        return None
    series = df.set_index('date')['demand'].astype(float).resample('D').sum()
    payload = {
        'instances': [{'start': str(series.index[0].date()), 'target': series.tolist()}],
        'configuration': {'num_samples': 100, 'output_types': ['mean', 'quantiles'],
                          'quantiles': ['0.05', '0.5', '0.95']},
    }
    try:
        resp = get_sagemaker_runtime_client().invoke_endpoint(EndpointName=SAGEMAKER_ENDPOINT_NAME,
                                                 ContentType='application/json', Body=json.dumps(payload))
        pred = json.loads(resp['Body'].read())['predictions'][0]
    except Exception as e:
        logger.warning(f"SageMaker forecast failed, falling back to statistical model: {e}")
        return None
    
    # Validate response structure before accessing keys
    if 'quantiles' not in pred:
        logger.warning("SageMaker response missing 'quantiles', falling back to statistical model")
        return None
    quantiles = pred['quantiles']
    if '0.05' not in quantiles or '0.95' not in quantiles:
        logger.warning("SageMaker response missing required quantile keys (0.05, 0.95), falling back to statistical model")
        return None
    
    dates = pd.date_range(series.index[-1] + timedelta(days=1), periods=len(pred['mean']), freq='D')
    out = pd.DataFrame({'date': dates, 'mean': pred['mean'],
                        'lower': quantiles['0.05'], 'upper': quantiles['0.95']})
    return out.head(horizon)


def make_forecast(df: pd.DataFrame, horizon: int) -> Tuple[pd.DataFrame, str]:
    """Generate forecast with caching support."""
    # Determine which method will be used
    method = 'sagemaker-deepar' if SAGEMAKER_ENDPOINT_NAME else 'exponential-smoothing'
    
    # Check cache first
    cached = forecast_cache.get(df.attrs.get('product_id', ''), df.attrs.get('warehouse_id', ''), 
                                 horizon, df, method)
    if cached is not None:
        return cached, method + '-cached'
    
    # Generate forecast
    forecast = sagemaker_forecast(df, horizon)
    if forecast is not None:
        result = forecast
        actual_method = 'sagemaker-deepar'
    else:
        result = statistical_forecast(df, horizon)
        actual_method = 'exponential-smoothing'
    
    # Cache the result
    forecast_cache.set(df.attrs.get('product_id', ''), df.attrs.get('warehouse_id', ''), 
                       horizon, df, actual_method, result)
    
    return result, actual_method


def calculate_reorder(product_id: str, warehouse_id: str, current_stock: int, daily_demand: pd.Series,
                      lead_time_days: int, service_level: float = 0.95, order_cost: float = 50.0,
                      holding_cost_per_unit_year: float = 2.0) -> ReorderCalculation:
    avg = float(daily_demand.mean()) if len(daily_demand) else 0.0
    std = float(daily_demand.std()) if len(daily_demand) > 1 else 0.0
    z = float(stats.norm.ppf(service_level))
    safety = int(np.ceil(z * std * np.sqrt(lead_time_days)))
    reorder_point = int(np.ceil(avg * lead_time_days + safety))
    annual = avg * 365
    eoq = int(np.ceil(np.sqrt(2 * annual * order_cost / holding_cost_per_unit_year))) if annual > 0 else 0
    return ReorderCalculation(product_id=product_id, warehouse_id=warehouse_id, current_stock=current_stock,
                              average_daily_demand=round(avg, 3), lead_time_days=lead_time_days,
                              safety_stock=safety, reorder_point=reorder_point, economic_order_quantity=eoq)


def detect_anomalies(df: pd.DataFrame, product_id: str, warehouse_id: str,
                     threshold: float = 3.0) -> List[AnomalyDetection]:
    series = df.set_index('date')['demand'].astype(float).resample('D').sum()
    expected = series.rolling(14, min_periods=7).median().shift(1)
    mad = (series - expected).abs().rolling(14, min_periods=7).median().shift(1).replace(0, np.nan)
    scores = ((series - expected) / (1.4826 * mad)).fillna(0.0)
    return [AnomalyDetection(product_id=product_id, warehouse_id=warehouse_id, date=d.to_pydatetime(),
                             expected_demand=float(expected[d]), actual_demand=float(series[d]),
                             anomaly_score=round(float(scores[d]), 3), is_anomaly=True)
            for d in scores.index if abs(scores[d]) >= threshold]


def build_alert(calc: ReorderCalculation) -> Optional[InventoryAlert]:
    stock, rp = calc.current_stock, calc.reorder_point
    if stock <= calc.safety_stock:
        severity, msg = AlertSeverity.CRITICAL, "Stock is at or below safety stock"
    elif stock <= rp:
        severity, msg = AlertSeverity.HIGH, "Stock is below the reorder point"
    elif rp and stock > 3 * (rp + calc.economic_order_quantity):
        severity, msg = AlertSeverity.LOW, "Possible overstock"
    else:
        return None
    return InventoryAlert(product_id=calc.product_id, warehouse_id=calc.warehouse_id, current_stock=stock,
                          reorder_point=rp, severity=severity, message=msg)


# ==================== Claude on Bedrock ====================
BEDROCK_MODEL_ID = os.getenv('BEDROCK_MODEL_ID', 'anthropic.claude-sonnet-5-5')
LLM_MAX_TOKENS = int(os.getenv('LLM_MAX_TOKENS', '2048'))
_claude_client = None


def get_claude_client():
    global _claude_client
    if _claude_client is None:
        from anthropic import AnthropicBedrockMantle
        _claude_client = AnthropicBedrockMantle(aws_region=AWS_REGION)
    return _claude_client


INSIGHTS_SYSTEM_PROMPT = (
    "You are an inventory planner. Given forecast and stock figures, write a short briefing for a "
    "warehouse manager: what demand is expected, whether to reorder now and how much, and any risk "
    "worth watching. Use only the numbers provided; 120 words at most, plain prose."
)


def generate_insights(context: Dict[str, Any]) -> str:
    response = get_claude_client().messages.create(
        model=BEDROCK_MODEL_ID,
        max_tokens=LLM_MAX_TOKENS,
        system=INSIGHTS_SYSTEM_PROMPT,
        output_config={'effort': 'low'},
        messages=[{'role': 'user', 'content': json.dumps(context, default=str)}],
    )
    if response.stop_reason == 'refusal':
        raise RuntimeError("Claude declined to generate insights")
    return ''.join(b.text for b in response.content if b.type == 'text').strip()


# ==================== API ====================
class ReorderRequest(BaseModel):
    product_id: str
    warehouse_id: str
    current_stock: int = Field(..., ge=0)
    lead_time_days: int = Field(7, ge=1, le=180)
    service_level: float = Field(0.95, gt=0.5, lt=1.0)


class InsightsRequest(ReorderRequest):
    forecast_horizon: int = Field(30, ge=1, le=365)


def _load_or_404(product_id: str, warehouse_id: str) -> pd.DataFrame:
    try:
        df = load_historical_data(sanitize_string(product_id, 128), sanitize_string(warehouse_id, 128))
    except ValueError as e:
        raise HTTPException(status_code=422, detail=str(e))
    if df.empty:
        raise HTTPException(status_code=404, detail="No historical data for this product/warehouse")
    # Attach metadata for cache key generation
    df.attrs['product_id'] = product_id
    df.attrs['warehouse_id'] = warehouse_id
    return df


def _daily(df: pd.DataFrame) -> pd.Series:
    return df.set_index('date')['demand'].astype(float).resample('D').sum()


def _forecast_payload(forecast: pd.DataFrame, include_ci: bool) -> List[Dict[str, Any]]:
    rows = []
    for r in forecast.itertuples():
        row = {'date': r.date.date().isoformat(), 'demand': round(float(r.mean), 2)}
        if include_ci:
            row.update({'lower': round(float(r.lower), 2), 'upper': round(float(r.upper), 2)})
        rows.append(row)
    return rows


@app.get('/health')
def health():
    cache_stats = forecast_cache.get_stats()
    return {'status': 'healthy', 'forecast_backend': 'sagemaker' if SAGEMAKER_ENDPOINT_NAME else 'statistical',
            'model': BEDROCK_MODEL_ID, 'forecast_cache': cache_stats}


@app.post('/forecast')
def forecast(req: ForecastRequest):
    df = _load_or_404(req.product_id, req.warehouse_id)
    try:
        result, method = make_forecast(df, req.forecast_horizon)
    except ValueError as e:
        raise HTTPException(status_code=422, detail=str(e))
    total = float(result['mean'].sum())
    publish_cloudwatch_metric('ForecastsGenerated', 1)
    # Track cache hit/miss
    cache_stats = forecast_cache.get_stats()
    publish_cloudwatch_metric('ForecastCacheHitRate', cache_stats['hit_rate'] * 100, 'Percent')
    store_in_opensearch('forecasts', {'product_id': req.product_id, 'warehouse_id': req.warehouse_id,
                                      'method': method, 'total_demand': total,
                                      'generated_at': datetime.utcnow().isoformat()})
    return {'product_id': req.product_id, 'warehouse_id': req.warehouse_id, 'method': method,
            'total_forecast_demand': round(total, 2),
            'forecast': _forecast_payload(result, req.include_confidence_intervals)}


@app.post('/reorder', response_model=ReorderCalculation)
def reorder(req: ReorderRequest):
    df = _load_or_404(req.product_id, req.warehouse_id)
    calc = calculate_reorder(req.product_id, req.warehouse_id, req.current_stock, _daily(df).tail(90),
                             req.lead_time_days, req.service_level)
    alert = build_alert(calc)
    if alert:
        publish_event('InventoryAlert', alert.model_dump())
    return calc


@app.post('/what-if')
def what_if(scenario: WhatIfScenario, current_stock: int = Query(..., ge=0)):
    df = _load_or_404(scenario.product_id, scenario.warehouse_id)
    result, method = make_forecast(df, scenario.duration_days)
    baseline = float(result['mean'].sum())
    adjusted = baseline * scenario.demand_multiplier
    remaining = current_stock - adjusted
    daily = adjusted / scenario.duration_days
    return {'scenario': scenario.scenario_name, 'method': method, 'baseline_demand': round(baseline, 2),
            'scenario_demand': round(adjusted, 2), 'projected_ending_stock': round(remaining, 2),
            'stockout_expected': remaining < 0,
            'days_of_cover': round(current_stock / daily, 1) if daily > 0 else None}


@app.get('/anomalies', response_model=List[AnomalyDetection])
def anomalies(product_id: str, warehouse_id: str, threshold: float = Query(3.0, ge=1.0, le=10.0)):
    df = _load_or_404(product_id, warehouse_id)
    found = detect_anomalies(df, product_id, warehouse_id, threshold)
    if found:
        publish_cloudwatch_metric('DemandAnomalies', len(found))
    return found


@app.post('/insights')
def insights(req: InsightsRequest):
    df = _load_or_404(req.product_id, req.warehouse_id)
    result, method = make_forecast(df, req.forecast_horizon)
    calc = calculate_reorder(req.product_id, req.warehouse_id, req.current_stock, _daily(df).tail(90),
                             req.lead_time_days, req.service_level)
    alert = build_alert(calc)
    context = {'reorder': calc.model_dump(), 'forecast_method': method,
               'forecast_horizon_days': req.forecast_horizon,
               'forecast_total_demand': round(float(result['mean'].sum()), 1),
               'forecast_peak_day': result.loc[result['mean'].idxmax(), 'date'].date().isoformat(),
               'alert': alert.model_dump() if alert else None}
    try:
        narrative = generate_insights(context)
    except Exception as e:
        logger.error(f"Insight generation failed: {e}")
        raise HTTPException(status_code=502, detail="Could not generate insights")
    return {**context, 'insights': narrative}


@app.get('/cache/stats')
def cache_stats():
    """Return forecast cache statistics."""
    return forecast_cache.get_stats()


@app.post('/cache/clear')
def clear_cache():
    """Clear the forecast cache."""
    forecast_cache.clear()
    return {'status': 'cleared'}


if __name__ == '__main__':
    import uvicorn
    uvicorn.run(app, host=os.getenv('HOST', '0.0.0.0'), port=int(os.getenv('PORT', '8000')))
