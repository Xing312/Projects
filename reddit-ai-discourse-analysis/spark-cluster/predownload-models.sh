#!/bin/bash

################################################################################
# Pre-download and Distribute Spark NLP Models
#
# Downloads models locally first, then distributes to all cluster nodes
# This avoids corrupted downloads from parallel Spark workers
#
# Usage: ./predownload-models.sh
################################################################################

set -e

# Colors for output
RED='\033[0;31m'
GREEN='\033[0;32m'
BLUE='\033[0;34m'
NC='\033[0m'

log_info() {
    echo -e "${BLUE}[INFO]${NC} $1"
}

log_success() {
    echo -e "${GREEN}[SUCCESS]${NC} $1"
}

log_error() {
    echo -e "${RED}[ERROR]${NC} $1"
}

# Check if cluster-config.txt exists
if [ ! -f "cluster-config.txt" ]; then
    log_error "cluster-config.txt not found"
    exit 1
fi

# Get the directory where this script is located
SCRIPT_DIR="$( cd "$( dirname "${BASH_SOURCE[0]}" )" && pwd )"

# Load cluster configuration
source cluster-config.txt

# Convert KEY_FILE to absolute path if it's relative
if [[ "$KEY_FILE" != /* ]]; then
    KEY_FILE="$SCRIPT_DIR/$KEY_FILE"
fi

# SSH options
SSH_OPTS="-i $KEY_FILE -o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null -o LogLevel=ERROR"

echo ""
log_info "Pre-downloading Spark NLP models locally..."
echo ""

# Create temporary Python script to download models
cat > /tmp/download_models.py << 'PYTHON_SCRIPT'
import sparknlp
from sparknlp.annotator import ViveknSentimentModel
from pyspark.sql import SparkSession

# Create local Spark session for downloading
spark = SparkSession.builder \
    .appName("ModelDownloader") \
    .master("local[1]") \
    .config("spark.driver.memory", "2g") \
    .config("spark.jars.packages", "com.johnsnowlabs.nlp:spark-nlp_2.12:5.1.3") \
    .getOrCreate()

print("Downloading Vivekn Sentiment model...")
vivekn = ViveknSentimentModel.pretrained(name="sentiment_vivekn", lang="en")
print("Model downloaded successfully!")

spark.stop()
PYTHON_SCRIPT

# Download models locally
log_info "Downloading models to local machine..."
cd "$SCRIPT_DIR"
uv run python /tmp/download_models.py

if [ ! -d ~/cache_pretrained/sentiment_vivekn_en_2.0.2_2.4_1556663184035 ]; then
    log_error "Model download failed - cache directory not created"
    exit 1
fi

log_success "Models downloaded to ~/cache_pretrained/"
echo ""

# Create tarball of models
log_info "Creating tarball of models..."
cd ~
tar -czf spark_nlp_models.tar.gz cache_pretrained/
log_success "Tarball created: ~/spark_nlp_models.tar.gz"
echo ""

# Return to the script directory
cd "$SCRIPT_DIR"

# Function to distribute models to a node
distribute_to_node() {
    local NODE_NAME=$1
    local NODE_IP=$2

    log_info "Distributing models to $NODE_NAME ($NODE_IP)..."

    # Copy tarball to node
    scp $SSH_OPTS ~/spark_nlp_models.tar.gz ubuntu@$NODE_IP:~/

    # Extract on node
    ssh $SSH_OPTS ubuntu@$NODE_IP 'bash -s' <<'EXTRACT'
set -e

# Remove old cache if exists
rm -rf ~/cache_pretrained

# Extract models
tar -xzf ~/spark_nlp_models.tar.gz

# Clean up tarball
rm ~/spark_nlp_models.tar.gz

# Verify extraction
if [ -d ~/cache_pretrained/sentiment_vivekn_en_2.0.2_2.4_1556663184035 ]; then
    echo "Models extracted successfully"
else
    echo "ERROR: Model extraction failed"
    exit 1
fi
EXTRACT

    log_success "$NODE_NAME models installed"
}

# Distribute to all nodes
distribute_to_node "Master" $MASTER_PUBLIC_IP
distribute_to_node "Worker 1" $WORKER1_PUBLIC_IP
distribute_to_node "Worker 2" $WORKER2_PUBLIC_IP
distribute_to_node "Worker 3" $WORKER3_PUBLIC_IP

# Clean up local tarball
rm ~/spark_nlp_models.tar.gz

echo ""
log_success "All models distributed to cluster!"
echo ""
log_info "Models installed on all 4 nodes:"
log_info "  - sentiment_vivekn (Vivekn Sentiment Model)"
echo ""
log_info "Ready to run analysis without model downloads:"
echo "  ssh -i $KEY_FILE ubuntu@$MASTER_PUBLIC_IP"
echo "  cd ~/"
echo "  export MASTER_PRIVATE_IP=\$(hostname -I | awk '{print \$1}')"
echo "  uv run python news_sentiment_analysis_cluster.py --s3-bucket bigdatateaching --sample"
echo ""