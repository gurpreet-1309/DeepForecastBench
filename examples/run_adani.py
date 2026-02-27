from deepforecastbench.pipeline import ForecastPipeline

pipeline = ForecastPipeline()
y_true, y_pred = pipeline.run()

print("Execution completed.")