# Evaluation of other models

Scripts that run other published models through the same evaluation as Loocas will go here, one folder per model. Nothing is here yet.

Every script should use `loocas.evaluation` for the scores, so that all models share start times, truth, grid and regions. Each folder
states the source of the weights, the forecast steps and how the model's grid was converted to 240 × 121.

The official scores of many models are already available: `loocas download reference` fetches them, `loocas compare` prints a table.
