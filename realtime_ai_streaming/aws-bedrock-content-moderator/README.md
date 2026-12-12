# AWS Bedrock Content Moderator

AI-powered content moderation system using AWS Bedrock for analyzing and filtering user-generated content in real-time.

## Features

- Real-time content analysis
- Multi-language support
- Custom moderation rules
- API integration

## AWS Services Used

- opensearch
- api_gateway
- ecs
- sagemaker

## Prerequisites

- Python 3.10+
- AWS Account with appropriate permissions
- AWS CLI configured

## Installation

```bash
pip install -r requirements.txt
```

## Configuration

Copy `.env.example` to `.env` and fill in your AWS credentials:

```bash
cp .env.example .env
```

## Usage

```bash
streamlit run app.py
```

## AWS Deployment

Deploy the infrastructure using the provided CloudFormation template:

```bash
cd aws
chmod +x deploy.sh
./deploy.sh
```

## Use Case

Social media platforms and community forums

## Difficulty Level

Intermediate

## License

MIT
