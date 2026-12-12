#!/bin/bash
# Deployment script for AWS Bedrock Content Moderator

set -e

echo "Deploying AWS Bedrock Content Moderator to AWS..."

# Set AWS region
export AWS_REGION=${AWS_REGION:-us-east-1}

# Deploy CloudFormation stack
aws cloudformation deploy \
    --template-file cloudformation/template.yaml \
    --stack-name aws-bedrock-content-moderator \
    --capabilities CAPABILITY_IAM \
    --region $AWS_REGION

echo "Deployment complete!"
