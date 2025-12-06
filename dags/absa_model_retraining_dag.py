"""
ABSA Model Retraining Pipeline DAG
Automatically trains, evaluates, and updates ABSA model
"""

from airflow import DAG
from airflow.operators.python import PythonOperator
from airflow.operators.bash import BashOperator
from airflow.sensors.filesystem import FileSensor
from datetime import datetime, timedelta
import logging

default_args = {
    'owner': 'airflow',
    'depends_on_past': False,
    'start_date': datetime(2025, 10, 28),
    'email_on_failure': False,
    'email_on_retry': False,
    'retries': 1,
    'retry_delay': timedelta(minutes=5),
}

dag = DAG(
    'absa_model_retraining',
    default_args=default_args,
    description='Automated ABSA model retraining and deployment pipeline',
    schedule_interval='0 2 * * 0',  # Weekly at 2 AM on Sunday
    catchup=False,
    tags=['absa', 'ml', 'retraining'],
)

# Task 1: Check if enough data is available for training


def check_training_data(**context):
    """Check if sufficient training data exists"""
    import psycopg2

    logging.info("Checking training data availability...")

    conn = psycopg2.connect(
        host="postgres",
        database="airflow",
        user="airflow",
        password="airflow"
    )

    cursor = conn.cursor()
    cursor.execute(
        "SELECT COUNT(*) FROM absa_results WHERE reviewtext IS NOT NULL")
    count = cursor.fetchone()[0]
    conn.close()

    MIN_SAMPLES = 100  # Minimum samples required for training

    logging.info(f"Found {count} training samples (minimum: {MIN_SAMPLES})")

    if count < MIN_SAMPLES:
        raise ValueError(
            f"Insufficient training data: {count} < {MIN_SAMPLES}")

    # Push to XCom
    context['ti'].xcom_push(key='num_samples', value=count)

    return count


check_data = PythonOperator(
    task_id='check_training_data',
    python_callable=check_training_data,
    dag=dag,
)

# Task 2: Train new model
train_model = BashOperator(
    task_id='train_new_model',
    bash_command="""
    python /opt/airflow/projects/absa_streaming/scripts/train_absa_model.py
    """,
    dag=dag,
)

# Task 3: Evaluate and compare models
evaluate_model = BashOperator(
    task_id='evaluate_and_compare',
    bash_command="""
    python /opt/airflow/projects/absa_streaming/scripts/evaluate_model.py
    """,
    dag=dag,
)

# Task 4: Promote model if better
# Task 4: Promote model if better
def promote_model_logic(**context):
    import os
    import shutil
    import logging

    NEW_MODEL_PATH = "/opt/airflow/models/absa_model_new.pt"
    CURRENT_MODEL_PATH = "/opt/airflow/models/best_absa_hardshare.pt"
    METRICS_PATH = "/opt/airflow/models/absa_model_new_metrics.json"
    CURRENT_METRICS_PATH = "/opt/airflow/models/absa_model_current_metrics.json"
    MODEL_UPDATE_SIGNAL = "/opt/airflow/models/.model_updated"

    if not os.path.exists(NEW_MODEL_PATH):
        logging.info("No new model found to promote.")
        return

    logging.info(f"Promoting new model from {NEW_MODEL_PATH} to {CURRENT_MODEL_PATH}")
    
    # Backup current model if exists
    if os.path.exists(CURRENT_MODEL_PATH):
        shutil.copy2(CURRENT_MODEL_PATH, CURRENT_MODEL_PATH + ".bak")
    
    # Move new model to current
    shutil.move(NEW_MODEL_PATH, CURRENT_MODEL_PATH)
    
    # Move metrics
    if os.path.exists(METRICS_PATH):
        shutil.move(METRICS_PATH, CURRENT_METRICS_PATH)
        
    # Create signal file
    with open(MODEL_UPDATE_SIGNAL, 'w') as f:
        f.write(datetime.now().isoformat())
        
    logging.info("✅ Model promoted successfully. Signal file created.")

promote_model = PythonOperator(
    task_id='promote_model',
    python_callable=promote_model_logic,
    dag=dag,
)

# Task 5: Log deployment


def log_deployment(**context):
    """Log model deployment information"""
    import json

    ti = context['ti']
    num_samples = ti.xcom_pull(
        task_ids='check_training_data', key='num_samples')

    logging.info("=" * 60)
    logging.info("ABSA MODEL DEPLOYMENT SUMMARY")
    logging.info("=" * 60)
    logging.info(f"Training samples: {num_samples}")
    logging.info(f"Deployment time: {datetime.now().isoformat()}")

    # Load metrics if available
    try:
        with open('/opt/airflow/models/absa_model_current_metrics.json', 'r') as f:
            metrics = json.load(f)
            logging.info(
                f"Model accuracy: {metrics['overall']['accuracy']:.4f}")
            logging.info(
                f"Model F1-score: {metrics['overall']['f1_score']:.4f}")
    except Exception as e:
        logging.warning(f"Could not load metrics: {e}")

    logging.info("=" * 60)
    logging.info("✅ Model successfully deployed to production!")
    logging.info(
        "🔄 Streaming consumers will automatically reload the new model")
    logging.info("=" * 60)


log_task = PythonOperator(
    task_id='log_deployment',
    python_callable=log_deployment,
    dag=dag,
)

# Task 6: Cleanup temporary files
cleanup = BashOperator(
    task_id='cleanup_temp_files',
    bash_command="""
    echo "🧹 Cleaning up temporary files..."
    # Keep backup and current, remove new (already promoted)
    if [ -f /opt/airflow/models/absa_model_new.pt ]; then
        rm /opt/airflow/models/absa_model_new.pt
        rm /opt/airflow/models/absa_model_new_metrics.json
        echo '✅ Cleanup completed'
    fi
    """,
    dag=dag,
)

# Task 7: Send notification (placeholder)


def send_notification(**context):
    """Send notification about model update"""
    logging.info("📧 Notification: ABSA model has been updated!")
    logging.info("New model is now live in production streaming pipeline.")
    # TODO: Add email/Slack notification here


notify = PythonOperator(
    task_id='send_notification',
    python_callable=send_notification,
    dag=dag,
)

# Define task dependencies
check_data >> train_model >> evaluate_model >> promote_model >> log_task >> cleanup >> notify
