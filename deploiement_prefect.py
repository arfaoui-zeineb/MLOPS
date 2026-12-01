from prefect import serve
from prefect.client.schemas.schedules import CronSchedule

from pipeline_prefect import all_flow, api_flow

TIMEZONE = "Africa/Tunis"

if __name__ == "__main__":
    # Déploiement 1 : pipeline complet, planifié tous les jours à 12h21
    all_deployment = all_flow.to_deployment(
        name="ml-pipeline-all",
        schedules=[
            CronSchedule(
                cron="21 12 * * *",
                timezone=TIMEZONE,
            )
        ],
        tags=["mlops", "full-pipeline"],
    )

    # Déploiement 2 (Atelier 4) : lancement de l'API FastAPI, à la demande
    api_deployment = api_flow.to_deployment(
        name="ml-api-fastapi",
        tags=["mlops", "api", "fastapi"],
    )

    serve(all_deployment, api_deployment)
