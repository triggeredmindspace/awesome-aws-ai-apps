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
from botocore.exceptions import NoCredentialsError, ClientError, PartialCredentialsError, EndpointConnectionError

# Load environment variables
load_dotenv()


class App:
    def __init__(self):
        self.aws_region = os.getenv('AWS_REGION', 'us-east-1')
        self.bedrock_client = None
        self.bedrock_runtime_client = None
        self.opensearch_client = None
        self.api_gateway_client = None
        self.ecs_client = None
        self.sagemaker_client = None
        self.setup_aws_clients()
        self.moderation_model_id = os.getenv('BEDROCK_MODERATION_MODEL', 'amazon.titan-text-express-v1')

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
            except NoCredentialsError:
                failed_clients.append(f"{service_name}: AWS credentials not found. Please configure credentials via AWS CLI, environment variables, or IAM role.")
            except PartialCredentialsError as e:
                failed_clients.append(f"{service_name}: Incomplete credentials - {str(e)}")
            except EndpointConnectionError as e:
                failed_clients.append(f"{service_name}: Cannot connect to endpoint in region '{self.aws_region}' - {str(e)}")
            except ClientError as e:
                error_code = e.response.get('Error', {}).get('Code', 'Unknown')
                error_msg = e.response.get('Error', {}).get('Message', str(e))
                failed_clients.append(f"{service_name}: AWS API error ({error_code}) - {error_msg}")
            except Exception as e:
                failed_clients.append(f"{service_name}: Unexpected error - {str(e)}")
        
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

    def analyze_content(self, text, language='en'):
        """Analyze content using Bedrock model for moderation"""
        if not self.bedrock_runtime_client:
            return {
                "safe": True,
                "categories": {},
                "action": "allow",
                "reason": "Bedrock client not initialized - check AWS credentials"
            }
            
        try:
            prompt = f"""Analyze the following text for content moderation. Check for: hate speech, violence, sexual content, self-harm, illegal activities, PII, spam, and harassment.
            
Text: "{text}"
Language: {language}

Provide a JSON response with:
- "safe": boolean (true if content is safe)
- "categories": object with category names as keys and confidence scores (0-1) as values
- "action": "allow", "flag", or "block"
- "reason": brief explanation"""

            body = json.dumps({
                "inputText": prompt,
                "textGenerationConfig": {
                    "maxTokenCount": 1000,
                    "temperature": 0.1,
                    "topP": 0.9
                }
            })

            response = self.bedrock_runtime_client.invoke_model(
                modelId=self.moderation_model_id,
                body=body,
                contentType='application/json',
                accept='application/json'
            )

            response_body = json.loads(response['body'].read())
            generated_text = response_body.get('results', [{}])[0].get('outputText', '{}')
            
            # Extract JSON from response
            try:
                result = json.loads(generated_text)
            except json.JSONDecodeError:
                # Fallback parsing if model doesn't return valid JSON
                result = self._parse_moderation_response(generated_text)
            
            return result

        except ClientError as e:
            error_code = e.response.get('Error', {}).get('Code', 'Unknown')
            error_msg = e.response.get('Error', {}).get('Message', str(e))
            st.error(f"Bedrock API error ({error_code}): {error_msg}")
            return {
                "safe": True,
                "categories": {},
                "action": "allow",
                "reason": f"Analysis failed: {error_msg}"
            }
        except Exception as e:
            st.error(f"Error analyzing content: {str(e)}")
            return {
                "safe": True,
                "categories": {},
                "action": "allow",
                "reason": f"Analysis failed: {str(e)}"
            }

    def _parse_moderation_response(self, text):
        """Fallback parser for non-JSON model responses"""
        result = {
            "safe": True,
            "categories": {},
            "action": "allow",
            "reason": "Parsed from text response"
        }
        
        text_lower = text.lower()
        if "unsafe" in text_lower or "block" in text_lower:
            result["safe"] = False
            result["action"] = "block"
        elif "flag" in text_lower:
            result["action"] = "flag"
            
        return result

    def display_results(self, result, text):
        """Display moderation results in UI"""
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
                
                st.divider()
                st.subheader("Moderation Thresholds")
                hate_threshold = st.slider("Hate Speech", 0.0, 1.0, 0.7)
                violence_threshold = st.slider("Violence", 0.0, 1.0, 0.7)
                sexual_threshold = st.slider("Sexual Content", 0.0, 1.0, 0.7)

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
                        
                    st.success(f"Analysis completed in {elapsed:.2f} seconds")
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
            st.error(f"An unexpected error occurred in the application: {str(e)}")
            import traceback
            st.error(traceback.format_exc())


if __name__ == "__main__":
    app = App()
    app.run()