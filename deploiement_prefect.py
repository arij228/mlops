from prefect import serve
from pipeline_prefect import (
    all_flow,
    install_flow,
    code_quality_flow,
    prepare_flow,
    train_flow,
    evaluate_flow,
    predict_flow,
    clean_flow,
)

if __name__ == "__main__":
    all_deploy = all_flow.to_deployment(
        name="ml-pipeline-all",
        cron="0 2 * * *",  # At 02:00 AM every day
        tags=["full-pipeline", "mlops"],
    )
    install_deploy = install_flow.to_deployment(
        name="ml-pipeline-install",
        tags=["mlops", "setup"],
    )
    code_deploy = code_quality_flow.to_deployment(
        name="ml-pipeline-code",
        tags=["mlops", "quality"],
    )
    prepare_deploy = prepare_flow.to_deployment(
        name="ml-pipeline-prepare",
        tags=["mlops", "data"],
    )
    train_deploy = train_flow.to_deployment(
        name="ml-pipeline-train",
        tags=["mlops", "training"],
    )
    evaluate_deploy = evaluate_flow.to_deployment(
        name="ml-pipeline-evaluate",
        tags=["evaluation", "mlops"],
    )
    predict_deploy = predict_flow.to_deployment(
        name="ml-pipeline-predict",
        tags=["mlops", "inference"],
    )
    clean_deploy = clean_flow.to_deployment(
        name="ml-pipeline-clean",
        tags=["maintenance", "mlops"],
    )

    serve(
        all_deploy,
        install_deploy,
        code_deploy,
        prepare_deploy,
        train_deploy,
        evaluate_deploy,
        predict_deploy,
        clean_deploy,
    )
