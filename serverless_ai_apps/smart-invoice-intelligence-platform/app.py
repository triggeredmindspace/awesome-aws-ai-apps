import os
import json
import uuid
import logging
import hashlib
from datetime import datetime, timedelta
from decimal import Decimal
from typing import Optional, List, Dict, Any
from enum import Enum

import boto3
from botocore.exceptions import ClientError
from fastapi import FastAPI, File, Form, UploadFile, HTTPException, Depends, BackgroundTasks, Header
from fastapi.security import HTTPBearer, HTTPAuthorizationCredentials
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field, validator
import uvicorn
from jose import JWTError, jwt

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

# Environment configuration
AWS_REGION = os.getenv('AWS_REGION', 'us-east-1')
S3_BUCKET = os.getenv('S3_BUCKET', 'invoice-intelligence-bucket')
DYNAMODB_INVOICES_TABLE = os.getenv('DYNAMODB_INVOICES_TABLE', 'invoices')
DYNAMODB_VENDORS_TABLE = os.getenv('DYNAMODB_VENDORS_TABLE', 'vendors')
DYNAMODB_PO_TABLE = os.getenv('DYNAMODB_PO_TABLE', 'purchase_orders')
DYNAMODB_AUDIT_TABLE = os.getenv('DYNAMODB_AUDIT_TABLE', 'audit_trail')
SNS_TOPIC_ARN = os.getenv('SNS_TOPIC_ARN', '')
COGNITO_USER_POOL_ID = os.getenv('COGNITO_USER_POOL_ID', '')
COGNITO_CLIENT_ID = os.getenv('COGNITO_CLIENT_ID', '')
JWT_SECRET = os.getenv('JWT_SECRET', 'your-secret-key')
JWT_ALGORITHM = os.getenv('JWT_ALGORITHM', 'HS256')
SAGEMAKER_ENDPOINT = os.getenv('SAGEMAKER_ENDPOINT', 'invoice-anomaly-detector')
EXCHANGE_RATE_API_KEY = os.getenv('EXCHANGE_RATE_API_KEY', '')
WEBHOOK_URLS = os.getenv('WEBHOOK_URLS', '').split(',')

# Initialize AWS clients
s3_client = boto3.client('s3', region_name=AWS_REGION)
textract_client = boto3.client('textract', region_name=AWS_REGION)
dynamodb = boto3.resource('dynamodb', region_name=AWS_REGION)
sns_client = boto3.client('sns', region_name=AWS_REGION)
sagemaker_runtime = boto3.client('sagemaker-runtime', region_name=AWS_REGION)
eventbridge_client = boto3.client('events', region_name=AWS_REGION)
cloudwatch_client = boto3.client('cloudwatch', region_name=AWS_REGION)
cognito_client = boto3.client('cognito-idp', region_name=AWS_REGION)

# Initialize DynamoDB tables
invoices_table = dynamodb.Table(DYNAMODB_INVOICES_TABLE)
vendors_table = dynamodb.Table(DYNAMODB_VENDORS_TABLE)
po_table = dynamodb.Table(DYNAMODB_PO_TABLE)
audit_table = dynamodb.Table(DYNAMODB_AUDIT_TABLE)

# FastAPI app initialization
app = FastAPI(
    title="Smart Invoice Intelligence Platform",
    description="AI-powered invoice processing and validation system",
    version="1.0.0"
)

# CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Security
security = HTTPBearer()


# Enums
class InvoiceStatus(str, Enum):
    PENDING = "pending"
    PROCESSING = "processing"
    VALIDATED = "validated"
    APPROVED = "approved"
    REJECTED = "rejected"
    PAID = "paid"
    ANOMALY_DETECTED = "anomaly_detected"


class Currency(str, Enum):
    USD = "USD"
    EUR = "EUR"
    GBP = "GBP"
    JPY = "JPY"
    CAD = "CAD"


# Pydantic models
class InvoiceLineItem(BaseModel):
    description: str
    quantity: float
    unit_price: Decimal
    total: Decimal
    tax_amount: Optional[Decimal] = None


class InvoiceData(BaseModel):
    invoice_id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    invoice_number: str
    vendor_name: str
    vendor_id: Optional[str] = None
    invoice_date: str
    due_date: str
    currency: Currency
    subtotal: Decimal
    tax_amount: Decimal
    total_amount: Decimal
    line_items: List[InvoiceLineItem]
    po_number: Optional[str] = None
    status: InvoiceStatus = InvoiceStatus.PENDING
    confidence_score: Optional[float] = None
    anomaly_flags: List[str] = []
    created_at: str = Field(default_factory=lambda: datetime.utcnow().isoformat())
    updated_at: str = Field(default_factory=lambda: datetime.utcnow().isoformat())

    class Config:
        use_enum_values = True


class VendorData(BaseModel):
    vendor_id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    vendor_name: str
    tax_id: Optional[str] = None
    address: Optional[str] = None
    email: Optional[str] = None
    phone: Optional[str] = None
    payment_terms: Optional[str] = None
    average_invoice_amount: Optional[Decimal] = None
    total_invoices: int = 0
    created_at: str = Field(default_factory=lambda: datetime.utcnow().isoformat())


class PurchaseOrder(BaseModel):
    po_number: str
    vendor_id: str
    po_date: str
    expected_amount: Decimal
    currency: Currency
    line_items: List[InvoiceLineItem]
    status: str = "open"
    matched_invoice_id: Optional[str] = None


class ApprovalWorkflow(BaseModel):
    invoice_id: str
    approver_email: str
    approval_status: str = "pending"
    comments: Optional[str] = None
    approved_at: Optional[str] = None


class AnalyticsQuery(BaseModel):
    start_date: str
    end_date: str
    vendor_id: Optional[str] = None
    currency: Optional[Currency] = None


# Helper functions
def verify_token(credentials: HTTPAuthorizationCredentials = Depends(security)) -> Dict[str, Any]:
    """
    Verify JWT token and return user information.
    
    Args:
        credentials: HTTP authorization credentials
        
    Returns:
        Decoded token payload
        
    Raises:
        HTTPException: If token is invalid
    """
    try:
        token = credentials.credentials
        payload = jwt.decode(token, JWT_SECRET, algorithms=[JWT_ALGORITHM])
        return payload
    except JWTError as e:
        logger.error(f"Token verification failed: {str(e)}")
        raise HTTPException(status_code=401, detail="Invalid authentication credentials")


def _to_dynamo(value: Any) -> Any:
    """Convert floats (recursively) to Decimal for DynamoDB."""
    return json.loads(json.dumps(value, default=str), parse_float=Decimal)


def _from_dynamo(value: Any) -> Any:
    return json.loads(json.dumps(value, default=lambda o: float(o) if isinstance(o, Decimal) else str(o)))


def log_audit_trail(
    action: str,
    resource_type: str,
    resource_id: str,
    user_id: str,
    details: Dict[str, Any]
) -> None:
    """Log an audit trail entry to DynamoDB. Failures are logged, never raised."""
    try:
        audit_table.put_item(Item=_to_dynamo({
            'audit_id': str(uuid.uuid4()),
            'timestamp': datetime.utcnow().isoformat(),
            'action': action,
            'resource_type': resource_type,
            'resource_id': resource_id,
            'user_id': user_id,
            'details': details,
        }))
    except ClientError as e:
        logger.error(f"Failed to write audit trail: {e}")


def publish_metric(name: str, value: float, unit: str = 'Count') -> None:
    try:
        cloudwatch_client.put_metric_data(
            Namespace='InvoiceIntelligence',
            MetricData=[{'MetricName': name, 'Value': value, 'Unit': unit}],
        )
    except ClientError as e:
        logger.warning(f"Failed to publish metric {name}: {e}")


def notify(subject: str, message: Dict[str, Any]) -> None:
    if not SNS_TOPIC_ARN:
        return
    try:
        sns_client.publish(TopicArn=SNS_TOPIC_ARN, Subject=subject[:100], Message=json.dumps(message, default=str))
    except ClientError as e:
        logger.error(f"SNS publish failed: {e}")


# ==================== Claude on Bedrock ====================
BEDROCK_MODEL_ID = os.getenv('BEDROCK_MODEL_ID', 'anthropic.claude-sonnet-5-5')
LLM_MAX_TOKENS = int(os.getenv('LLM_MAX_TOKENS', '4096'))
_claude_client = None


def get_claude_client():
    """Lazily create the Anthropic Bedrock (Mantle) client."""
    global _claude_client
    if _claude_client is None:
        from anthropic import AnthropicBedrockMantle
        _claude_client = AnthropicBedrockMantle(aws_region=AWS_REGION)
    return _claude_client


EXTRACTION_SYSTEM_PROMPT = """You turn OCR output from invoices into structured data.
Return JSON only, with these keys: invoice_number, vendor_name, invoice_date (YYYY-MM-DD),
due_date (YYYY-MM-DD), currency (one of USD, EUR, GBP, JPY, CAD), subtotal, tax_amount,
total_amount, po_number (null if absent), line_items (list of objects with description,
quantity, unit_price, total, tax_amount), and confidence (0.0-1.0, how sure you are the
fields are correct). Use numbers, not strings, for amounts. If a field is missing from the
document, use null rather than guessing."""


def extract_invoice_fields(ocr_text: str, hints: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """Ask Claude to structure Textract output into invoice fields."""
    user = f"<ocr>\n{ocr_text}\n</ocr>"
    if hints:
        user += f"\n<submitter_hints>{json.dumps(hints)}</submitter_hints>"
    response = get_claude_client().messages.create(
        model=BEDROCK_MODEL_ID,
        max_tokens=LLM_MAX_TOKENS,
        system=EXTRACTION_SYSTEM_PROMPT,
        messages=[{"role": "user", "content": user}],
    )
    if response.stop_reason == "refusal":
        raise ValueError("Model declined to process this document")
    text = "".join(b.text for b in response.content if b.type == "text")
    start, end = text.find("{"), text.rfind("}")
    if start == -1 or end == -1:
        raise ValueError("Model response did not contain JSON")
    return json.loads(text[start:end + 1])


# ==================== Document processing ====================
def textract_to_text(document_bytes: bytes) -> str:
    """Run Textract AnalyzeExpense and flatten summary fields, line items and raw lines to text."""
    resp = textract_client.analyze_expense(Document={'Bytes': document_bytes})
    lines: List[str] = []
    for doc in resp.get('ExpenseDocuments', []):
        for field in doc.get('SummaryFields', []):
            label = (field.get('LabelDetection') or field.get('Type') or {}).get('Text', '')
            value = field.get('ValueDetection', {}).get('Text', '')
            if value:
                lines.append(f"{label}: {value}")
        for group in doc.get('LineItemGroups', []):
            for item in group.get('LineItems', []):
                cells = [f"{(f.get('Type') or {}).get('Text', '')}={f.get('ValueDetection', {}).get('Text', '')}"
                         for f in item.get('LineItemExpenseFields', [])]
                lines.append("LINE ITEM: " + "; ".join(cells))
        for block in doc.get('Blocks', []):
            if block.get('BlockType') == 'LINE':
                lines.append(block.get('Text', ''))
    return "\n".join(lines)


def validate_invoice(invoice: InvoiceData) -> List[str]:
    """Rule-based checks; returns a list of anomaly flags."""
    flags: List[str] = []
    tolerance = Decimal('0.02')
    if abs(invoice.subtotal + invoice.tax_amount - invoice.total_amount) > tolerance:
        flags.append('total_mismatch')
    if invoice.line_items:
        line_sum = sum((li.total for li in invoice.line_items), Decimal('0'))
        if abs(line_sum - invoice.subtotal) > tolerance:
            flags.append('line_items_do_not_sum_to_subtotal')
    try:
        if datetime.fromisoformat(invoice.due_date) < datetime.fromisoformat(invoice.invoice_date):
            flags.append('due_date_before_invoice_date')
    except ValueError:
        flags.append('unparseable_dates')
    if invoice.total_amount <= 0:
        flags.append('non_positive_total')
    return flags


def match_purchase_order(invoice: InvoiceData) -> List[str]:
    if not invoice.po_number:
        return ['missing_po']
    try:
        po = po_table.get_item(Key={'po_number': invoice.po_number}).get('Item')
    except ClientError as e:
        logger.warning(f"PO lookup failed: {e}")
        return []
    if not po:
        return ['po_not_found']
    flags = []
    expected = Decimal(str(po.get('expected_amount', 0)))
    if expected and abs(invoice.total_amount - expected) / expected > Decimal('0.05'):
        flags.append('po_amount_variance')
    if po.get('status') != 'open':
        flags.append('po_not_open')
    return flags


def detect_duplicate(invoice: InvoiceData) -> bool:
    try:
        resp = invoices_table.scan(
            FilterExpression='invoice_number = :n AND vendor_name = :v',
            ExpressionAttributeValues={':n': invoice.invoice_number, ':v': invoice.vendor_name},
            ProjectionExpression='invoiceId',
        )
        return any(i['invoiceId'] != invoice.invoice_id for i in resp.get('Items', []))
    except ClientError as e:
        logger.warning(f"Duplicate check failed: {e}")
        return False


def score_anomaly(invoice: InvoiceData) -> Optional[float]:
    """Optional SageMaker anomaly score; None when the endpoint is unavailable."""
    if not SAGEMAKER_ENDPOINT:
        return None
    try:
        payload = json.dumps({'total_amount': float(invoice.total_amount),
                              'line_count': len(invoice.line_items),
                              'vendor_name': invoice.vendor_name})
        resp = sagemaker_runtime.invoke_endpoint(EndpointName=SAGEMAKER_ENDPOINT,
                                                 ContentType='application/json', Body=payload)
        return float(json.loads(resp['Body'].read()).get('anomaly_score', 0.0))
    except Exception as e:
        logger.info(f"Anomaly endpoint unavailable: {e}")
        return None


def build_invoice(invoice_id: str, fields: Dict[str, Any]) -> InvoiceData:
    def dec(v: Any) -> Decimal:
        return Decimal(str(v if v is not None else 0))
    items = [InvoiceLineItem(description=str(li.get('description') or ''),
                             quantity=float(li.get('quantity') or 0),
                             unit_price=dec(li.get('unit_price')), total=dec(li.get('total')),
                             tax_amount=dec(li['tax_amount']) if li.get('tax_amount') is not None else None)
             for li in fields.get('line_items') or []]
    currency = fields.get('currency') or 'USD'
    return InvoiceData(
        invoice_id=invoice_id,
        invoice_number=str(fields.get('invoice_number') or 'UNKNOWN'),
        vendor_name=str(fields.get('vendor_name') or 'UNKNOWN'),
        invoice_date=str(fields.get('invoice_date') or datetime.utcnow().date().isoformat()),
        due_date=str(fields.get('due_date') or fields.get('invoice_date') or datetime.utcnow().date().isoformat()),
        currency=currency if currency in Currency._value2member_map_ else 'USD',
        subtotal=dec(fields.get('subtotal')), tax_amount=dec(fields.get('tax_amount')),
        total_amount=dec(fields.get('total_amount')), line_items=items,
        po_number=fields.get('po_number'),
        confidence_score=float(fields.get('confidence') or 0.0),
    )


def save_invoice(invoice: InvoiceData, upload_timestamp: str, s3_key: str, extra: Dict[str, Any] = None) -> None:
    item = invoice.dict()
    item.update({'invoiceId': invoice.invoice_id, 'uploadTimestamp': upload_timestamp,
                 'vendorId': invoice.vendor_id or invoice.vendor_name, 's3_key': s3_key})
    item.update(extra or {})
    invoices_table.put_item(Item=_to_dynamo(item))


def get_invoice_item(invoice_id: str) -> Optional[Dict[str, Any]]:
    from boto3.dynamodb.conditions import Key
    resp = invoices_table.query(KeyConditionExpression=Key('invoiceId').eq(invoice_id),
                                ScanIndexForward=False, Limit=1)
    items = resp.get('Items', [])
    return _from_dynamo(items[0]) if items else None


def process_invoice(invoice_id: str, s3_key: str, upload_timestamp: str, user_id: str,
                    hints: Dict[str, Any]) -> None:
    """Background pipeline: Textract -> Claude extraction -> validation -> persistence/notification."""
    try:
        body = s3_client.get_object(Bucket=S3_BUCKET, Key=s3_key)['Body'].read()
        fields = extract_invoice_fields(textract_to_text(body), hints)
        invoice = build_invoice(invoice_id, fields)
        flags = validate_invoice(invoice) + match_purchase_order(invoice)
        if detect_duplicate(invoice):
            flags.append('possible_duplicate')
        anomaly = score_anomaly(invoice)
        if anomaly is not None and anomaly > 0.8:
            flags.append('ml_anomaly')
        invoice.anomaly_flags = flags
        blocking = {f for f in flags if f != 'missing_po'}
        invoice.status = InvoiceStatus.ANOMALY_DETECTED if blocking else InvoiceStatus.VALIDATED
        invoice.updated_at = datetime.utcnow().isoformat()
        save_invoice(invoice, upload_timestamp, s3_key, {'anomaly_score': anomaly})
        publish_metric('InvoicesProcessed', 1)
        if blocking:
            notify(f"Invoice {invoice.invoice_number} needs review", {'invoice_id': invoice_id, 'flags': flags})
        eventbridge_client.put_events(Entries=[{
            'Source': 'invoice.intelligence', 'DetailType': 'InvoiceProcessed',
            'Detail': json.dumps({'invoice_id': invoice_id, 'status': invoice.status, 'flags': flags}),
        }])
        log_audit_trail('process', 'invoice', invoice_id, user_id, {'flags': flags})
    except Exception as e:
        logger.exception(f"Processing failed for invoice {invoice_id}")
        try:
            invoices_table.update_item(
                Key={'invoiceId': invoice_id, 'uploadTimestamp': upload_timestamp},
                UpdateExpression='SET #s = :s, error_message = :e',
                ExpressionAttributeNames={'#s': 'status'},
                ExpressionAttributeValues={':s': 'error', ':e': str(e)[:500]},
            )
        except ClientError:
            pass
        publish_metric('InvoiceProcessingErrors', 1)


# ==================== API ====================
ALLOWED_CONTENT_TYPES = {'application/pdf', 'image/png', 'image/jpeg', 'image/tiff'}
MAX_UPLOAD_BYTES = 10 * 1024 * 1024


class LoginRequest(BaseModel):
    username: str
    password: str


@app.get("/health")
def health():
    return {"status": "healthy", "model": BEDROCK_MODEL_ID}


@app.post("/auth/login")
def login(body: LoginRequest):
    """Authenticate against Cognito and return a short-lived API token."""
    if not COGNITO_CLIENT_ID:
        raise HTTPException(status_code=503, detail="Cognito is not configured")
    try:
        cognito_client.initiate_auth(ClientId=COGNITO_CLIENT_ID, AuthFlow='USER_PASSWORD_AUTH',
                                     AuthParameters={'USERNAME': body.username, 'PASSWORD': body.password})
    except ClientError:
        raise HTTPException(status_code=401, detail="Invalid username or password")
    token = jwt.encode({'sub': body.username, 'exp': datetime.utcnow() + timedelta(hours=1)},
                       JWT_SECRET, algorithm=JWT_ALGORITHM)
    return {"token": token}


@app.post("/invoices/upload", status_code=202)
async def upload_invoice(background_tasks: BackgroundTasks, file: UploadFile = File(...),
                         metadata: Optional[str] = Form(None), user: Dict[str, Any] = Depends(verify_token)):
    if file.content_type not in ALLOWED_CONTENT_TYPES:
        raise HTTPException(status_code=415, detail=f"Unsupported file type {file.content_type}")
    data = await file.read()
    if not data or len(data) > MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail="File is empty or larger than 10 MB")
    try:
        hints = json.loads(metadata) if metadata else {}
    except json.JSONDecodeError:
        raise HTTPException(status_code=400, detail="metadata must be JSON")
    invoice_id = f"inv-{uuid.uuid4().hex[:12]}"
    upload_ts = datetime.utcnow().isoformat()
    ext = os.path.splitext(file.filename or '')[1].lower()[:6]
    s3_key = f"invoices/{invoice_id}/original{ext}"
    s3_client.put_object(Bucket=S3_BUCKET, Key=s3_key, Body=data, ContentType=file.content_type,
                         Metadata={'sha256': hashlib.sha256(data).hexdigest()}, ServerSideEncryption='AES256')
    invoices_table.put_item(Item={'invoiceId': invoice_id, 'uploadTimestamp': upload_ts,
                                  'status': InvoiceStatus.PROCESSING.value, 's3_key': s3_key})
    user_id = str(user.get('sub', 'unknown'))
    log_audit_trail('upload', 'invoice', invoice_id, user_id, {'filename': file.filename})
    background_tasks.add_task(process_invoice, invoice_id, s3_key, upload_ts, user_id, hints)
    return {"invoice_id": invoice_id, "status": InvoiceStatus.PROCESSING.value}


@app.get("/invoices/{invoice_id}")
def get_invoice_status(invoice_id: str, user: Dict[str, Any] = Depends(verify_token)):
    item = get_invoice_item(invoice_id)
    if not item:
        raise HTTPException(status_code=404, detail="Invoice not found")
    return {k: item.get(k) for k in ('invoiceId', 'status', 'anomaly_flags', 'confidence_score',
                                     'uploadTimestamp', 'updated_at', 'error_message') if k in item}


@app.get("/invoices/{invoice_id}/data")
def get_invoice_data(invoice_id: str, user: Dict[str, Any] = Depends(verify_token)):
    item = get_invoice_item(invoice_id)
    if not item:
        raise HTTPException(status_code=404, detail="Invoice not found")
    item['validation_status'] = item.get('status')
    return item


@app.post("/invoices/{invoice_id}/approval")
def approve_invoice(invoice_id: str, body: ApprovalWorkflow, user: Dict[str, Any] = Depends(verify_token)):
    if body.approval_status not in ('approved', 'rejected'):
        raise HTTPException(status_code=400, detail="approval_status must be approved or rejected")
    item = get_invoice_item(invoice_id)
    if not item:
        raise HTTPException(status_code=404, detail="Invoice not found")
    invoices_table.update_item(
        Key={'invoiceId': invoice_id, 'uploadTimestamp': item['uploadTimestamp']},
        UpdateExpression='SET #s = :s, approver = :a, approval_comments = :c, approved_at = :t',
        ExpressionAttributeNames={'#s': 'status'},
        ExpressionAttributeValues={':s': body.approval_status, ':a': body.approver_email,
                                   ':c': body.comments or '', ':t': datetime.utcnow().isoformat()},
    )
    log_audit_trail(body.approval_status, 'invoice', invoice_id, str(user.get('sub')), body.dict())
    return {"invoice_id": invoice_id, "status": body.approval_status}


@app.post("/vendors", status_code=201)
def create_vendor(vendor: VendorData, user: Dict[str, Any] = Depends(verify_token)):
    vendors_table.put_item(Item=_to_dynamo(vendor.dict()))
    return vendor


@app.post("/purchase-orders", status_code=201)
def create_purchase_order(po: PurchaseOrder, user: Dict[str, Any] = Depends(verify_token)):
    po_table.put_item(Item=_to_dynamo(po.dict()))
    return po


@app.post("/analytics")
def invoice_analytics(query: AnalyticsQuery, user: Dict[str, Any] = Depends(verify_token)):
    items = [_from_dynamo(i) for i in invoices_table.scan().get('Items', [])]
    selected = [i for i in items
                if query.start_date <= str(i.get('invoice_date', '')) <= query.end_date
                and (not query.vendor_id or i.get('vendorId') == query.vendor_id)
                and (not query.currency or i.get('currency') == query.currency)]
    total = sum(float(i.get('total_amount', 0)) for i in selected)
    by_status: Dict[str, int] = {}
    for i in selected:
        by_status[i.get('status', 'unknown')] = by_status.get(i.get('status', 'unknown'), 0) + 1
    return {"invoice_count": len(selected), "total_amount": round(total, 2),
            "average_amount": round(total / len(selected), 2) if selected else 0.0,
            "by_status": by_status}


if __name__ == "__main__":
    uvicorn.run(app, host=os.getenv('HOST', '0.0.0.0'), port=int(os.getenv('PORT', '8000')))
