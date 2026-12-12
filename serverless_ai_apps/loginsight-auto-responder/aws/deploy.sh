#!/bin/bash
# Deployment script for LogInsight Auto-Responder

set -e

echo "Deploying LogInsight Auto-Responder to AWS..."

# Set AWS region
export AWS_REGION=${AWS_REGION:-us-east-1}

# Deploy CloudFormation stack
aws cloudformation deploy \
    --template-file cloudformation/template.yaml \
    --stack-name loginsight-auto-responder \
    --capabilities CAPABILITY_IAM \
    --region $AWS_REGION

echo "Deployment complete!"
