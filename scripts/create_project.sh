#!/bin/bash

###############################################################################
# LearningSystems Project Generator
#
# Usage:
#   ./scripts/create_project.sh <project_name>
#
# Example:
#   ./scripts/create_project.sh ctr_prediction
###############################################################################

set -e

# ---------------------------------------------------------------------------
# Validate input
# ---------------------------------------------------------------------------

if [ $# -ne 1 ]; then
    echo "Usage: $0 <project_name>"
    exit 1
fi

PROJECT_NAME="$1"
PROJECT_DIR="projects/$PROJECT_NAME"

# ---------------------------------------------------------------------------
# Check if project already exists
# ---------------------------------------------------------------------------

if [ -d "$PROJECT_DIR" ]; then
    echo "❌ Project '$PROJECT_NAME' already exists."
    exit 1
fi

echo ""
echo "Creating project: $PROJECT_NAME"
echo ""

# ---------------------------------------------------------------------------
# Create directory structure
# ---------------------------------------------------------------------------

mkdir -p "$PROJECT_DIR"

mkdir -p "$PROJECT_DIR/configs"

mkdir -p "$PROJECT_DIR/data/raw"
mkdir -p "$PROJECT_DIR/data/processed"

mkdir -p "$PROJECT_DIR/docs"

mkdir -p "$PROJECT_DIR/notebooks"

mkdir -p "$PROJECT_DIR/outputs"

mkdir -p "$PROJECT_DIR/src"

mkdir -p "$PROJECT_DIR/src/data"
mkdir -p "$PROJECT_DIR/src/features"
mkdir -p "$PROJECT_DIR/src/models"
mkdir -p "$PROJECT_DIR/src/training"
mkdir -p "$PROJECT_DIR/src/evaluation"
mkdir -p "$PROJECT_DIR/src/utils"

mkdir -p "$PROJECT_DIR/tests"

# ---------------------------------------------------------------------------
# Create files
# ---------------------------------------------------------------------------

touch "$PROJECT_DIR/requirements.txt"

# README
cat > "$PROJECT_DIR/README.md" << EOF
# ${PROJECT_NAME}

## Overview

TODO: Describe this project.

## Dataset

TODO

## Objectives

TODO

## Status

🚧 Project initialized.
EOF

# .gitignore
cat > "$PROJECT_DIR/.gitignore" << EOF
###############################################################################
# Data
###############################################################################

data/raw/
data/processed/

###############################################################################
# Model Outputs
###############################################################################

outputs/
*.pt
*.pth
*.ckpt

###############################################################################
# Python
###############################################################################

__pycache__/
.ipynb_checkpoints/

###############################################################################
# Virtual Environments
###############################################################################

.venv/
venv/
EOF

echo "✅ Project created successfully."
echo ""
echo "Location:"
echo "  $PROJECT_DIR"
echo ""