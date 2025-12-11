#include "perceptron.h"

/* Calculate the weighted sum + bias for a single row of inputs */
float calculateNetInput(float inputs[2], float *weights, float bias) {
    float sum = 0.0f;

    for (int i = 0; i < 2; i++) {
        sum += inputs[i] * weights[i];
    }

    return sum + bias;
}

int calculateStepFunction(float netInput) {
    return (netInput >= 0.0f) ? 1 : 0;
}

PerceptronSettings getDefaultSettings() {
    PerceptronSettings settings;
    settings.learning_rate = 0.1f;
    settings.max_epochs = 100;
    settings.enable_learning_rate_decay = true;
    return settings;
}

void initialiseTrainingLoop(float training_inputs[4][2], 
                            float *weights, 
                            float *targets, 
                            float *bias, 
                            int max_epochs, 
                            float learning_rate, 
                            bool enable_learning_rate_decay) 
{
    float current_learning_rate = learning_rate;

    for (int epoch = 0; epoch < max_epochs; epoch++) {

        // Learning rate decay is kinda overkill for our use case but still useful 
        if (enable_learning_rate_decay) {
            if (epoch > 50)
                current_learning_rate = learning_rate / 100.0f;
            else if (epoch > 25)
                current_learning_rate = learning_rate / 10.0f;
        }

        for (int i = 0; i < 4; i++) {
            float *input_row = training_inputs[i];

            float netInput = calculateNetInput(input_row, weights, *bias);
            int prediction = calculateStepFunction(netInput);

            float error = targets[i] - prediction;
            if (error == 0.0f) continue;

            // Update weights
            for (int k = 0; k < 2; k++) {
                weights[k] += error * input_row[k] * current_learning_rate;
            }

            // Update bias
            *bias += error * current_learning_rate;
        }
    }
}
