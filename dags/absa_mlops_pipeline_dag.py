"""
ABSA Streaming with Model Retraining Integration
Manages streaming pipeline and triggers retraining when needed
"""

from airflow import DAG
from airflow.operators.python import PythonOperator, BranchPythonOperator
from airflow.operators.bash import BashOperator
from airflow.operators.trigger_dagrun import TriggerDagRunOperator
from airflow.operators.dummy import DummyOperator
from datetime import datetime, timedelta
import logging

default_args = {
    'owner': 'airflow',
    'depends_on_past': False,
    'start_date': datetime(2025, 10, 28),
    'email_on_failure': False,
    'retries': 1,
    'retry_delay': timedelta(minutes=2),
}

dag = DAG(
    'absa_ml_ops_pipeline',
    default_args=default_args,
    description='ML Ops pipeline: Streaming + Auto Retraining',
    schedule_interval='@daily',
    catchup=False,
    tags=['absa', 'mlops', 'auto-retraining'],
)

# Check system health


def check_health(**context):
    import socket
    logging.info("🔍 System health check...")
    services = [('kafka', 9092), ('postgres', 5432)]
    
    for host, port in services:
        try:
            with socket.create_connection((host, port), timeout=5):
                logging.info(f"✅ {host}:{port} is reachable")
        except Exception as e:
            raise Exception(f"❌ {host}:{port} is not reachable! Error: {e}")
    logging.info("✅ All services healthy")


health = PythonOperator(task_id='check_health',
                        python_callable=check_health, dag=dag)

# Monitor data accumulation


def check_data(**context):
    import psycopg2
    conn = psycopg2.connect(host="postgres", database="airflow",
                            user="airflow", password="airflow")
    cursor = conn.cursor()
    cursor.execute(
        "SELECT COUNT(*) FROM absa_results WHERE created_at > NOW() - INTERVAL '7 days'")
    count = cursor.fetchone()[0]
    conn.close()

    logging.info(f"📊 Records (7 days): {count}")
    context['ti'].xcom_push(key='weekly_count', value=count)

    # Return branch decision
    return 'trigger_retraining' if count >= 200 else 'skip_retraining'


check = BranchPythonOperator(
    task_id='check_data', python_callable=check_data, dag=dag)

# Trigger retraining if enough data
trigger = TriggerDagRunOperator(
    task_id='trigger_retraining',
    trigger_dag_id='absa_model_retraining',
    wait_for_completion=False,
    dag=dag,
)

skip = DummyOperator(task_id='skip_retraining', dag=dag)

# Join point
join = DummyOperator(task_id='continue_monitoring',
                     trigger_rule='none_failed_min_one_success', dag=dag)

# Report


def report(**context):
    count = context['ti'].xcom_pull(task_ids='check_data', key='weekly_count')
    logging.info(f"""
    ╔═══════════════════════════════════════╗
    ║  ABSA ML-OPS DAILY REPORT            ║
    ║  Date: {datetime.now().strftime('%Y-%m-%d %H:%M')}              ║
    ║  Weekly records: {count}                  ║
    ╚═══════════════════════════════════════╝
    """)


report_task = PythonOperator(
    task_id='daily_report', python_callable=report, dag=dag)

health >> check
check >> [trigger, skip]
[trigger, skip] >> join >> report_task
