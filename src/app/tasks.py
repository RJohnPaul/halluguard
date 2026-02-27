from celery import Celery
from .config import CONFIG


celery_app = Celery("hallucination_tasks")
celery_app.conf.broker_url = CONFIG.celery_broker_url
celery_app.conf.result_backend = CONFIG.celery_result_backend


@celery_app.task
def verify_claims_async(payload: dict) -> dict:
    return {"status": "queued", "payload": payload}
